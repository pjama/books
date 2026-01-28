#!/usr/bin/env python3
"""
Book hierarchy visualization tool.

This script visualizes book content hierarchies from Mermaid diagrams.
It can optionally use an LLM to generate Mermaid diagrams from book descriptions.
"""

import re
import argparse
import os
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import ConnectionPatch, FancyBboxPatch
import textwrap


def deepen_hex_color(hex_str: str, amount: float = 0.85) -> str:
    """Deepen a hex color by the given amount."""
    if not hex_str:
        return '#000000'
    try:
        if hex_str.startswith('#'):
            hex_str = hex_str[1:]
        rgb = tuple(int(hex_str[i:i+2], 16) for i in (0, 2, 4))
        deepened_rgb = tuple(min(255, max(0, int(c * amount))) for c in rgb)
        return mcolors.rgb2hex(tuple(c/255.0 for c in deepened_rgb))
    except ValueError:
        return '#000000'


def generate_mermaid_from_llm(book_title: str, book_description: str = "", api_key: str = None) -> str:
    """
    Use an LLM to generate a Mermaid diagram for a book's content hierarchy.

    Args:
        book_title: The title of the book
        book_description: Optional description or summary of the book
        api_key: API key for the LLM service. If not provided, uses ANTHROPIC_API_KEY env var.

    Returns:
        A Mermaid diagram string representing the book's content hierarchy
    """
    try:
        import anthropic
    except ImportError:
        raise ImportError("Please install the anthropic package: pip install anthropic")

    if api_key is None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")

    if not api_key:
        raise ValueError("No API key provided. Set ANTHROPIC_API_KEY environment variable or pass api_key parameter.")

    client = anthropic.Anthropic(api_key=api_key)

    prompt = f"""Create a Mermaid diagram (graph TD format) representing the key concepts and hierarchy of the book "{book_title}".

{f'Book description: {book_description}' if book_description else ''}

Requirements:
1. Use graph TD format
2. Create a hierarchical structure with main topics as top-level nodes (use single letter IDs like A, B, C)
3. Each main topic should have subtopics (use IDs like A1, A2, B1, B2)
4. Subtopics can have detailed points (use IDs like A1a, A1b)
5. Node labels should be in square brackets with quotes: A["Topic Name"]
6. Use --> for edges
7. Keep labels concise but informative
8. Include 3-8 main topics depending on the book's scope
9. Output ONLY the Mermaid code, no explanation or markdown code blocks

Example format:
graph TD
    A["Main Topic 1"] --> A1["Subtopic 1.1"];
    A1 --> A1a["- Key point about this subtopic"];
    A --> A2["Subtopic 1.2"];
    B["Main Topic 2"] --> B1["Subtopic 2.1"];
"""

    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=4096,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return message.content[0].text


def visualize_mermaid_hierarchy(mermaid_code: str, book_title: str, output_path: str = None, show: bool = True):
    """
    Visualize a Mermaid hierarchy diagram for a book.

    Args:
        mermaid_code: The Mermaid diagram code (graph TD format)
        book_title: The title of the book (used as root node and filename)
        output_path: Optional output path for the image. If None, uses book title.
        show: Whether to display the plot interactively
    """
    G = nx.DiGraph()
    node_labels = {}

    # Add Book Title as a new root node
    BOOK_ROOT_NODE_ID = "BOOK_ROOT"
    G.add_node(BOOK_ROOT_NODE_ID)
    node_labels[BOOK_ROOT_NODE_ID] = book_title

    node_pattern = re.compile(r'(\w+)\["(.+?)"\]')
    edge_pattern = re.compile(r'(\w+)\s*-->\s*(\w+)')

    # Parse original nodes and labels
    for match in node_pattern.finditer(mermaid_code):
        node_id, label = match.groups()
        label = label.strip().lstrip("- ").lstrip("* ")
        node_labels[node_id] = label
        if not G.has_node(node_id):
            G.add_node(node_id)

    # Parse original edges
    # Strip out label segments to avoid parsing issues
    code_without_labels = re.sub(r'\[".*?"\]', '', mermaid_code)

    for match in edge_pattern.finditer(code_without_labels):
        parent_id, child_id = match.groups()
        if not G.has_node(parent_id):
            G.add_node(parent_id)
        if not G.has_node(child_id):
            G.add_node(child_id)
        G.add_edge(parent_id, child_id)

    # Identify original root nodes and make them children of BOOK_ROOT_NODE_ID
    original_roots = [n for n in G.nodes() if G.in_degree(n) == 0 and n != BOOK_ROOT_NODE_ID]
    for r_id in original_roots:
        G.add_edge(BOOK_ROOT_NODE_ID, r_id)

    # Connect any remaining orphan roots to BOOK_ROOT
    remaining_orphan_roots = [n for n in G.nodes() if n != BOOK_ROOT_NODE_ID and G.in_degree(n) == 0]
    for orphan_id in remaining_orphan_roots:
        if not G.has_edge(BOOK_ROOT_NODE_ID, orphan_id):
            G.add_edge(BOOK_ROOT_NODE_ID, orphan_id)

    # Node Depths and Colors
    node_depths = {}
    node_colors = {}
    book_root_color = '#6c757d'
    section_base_colors_list = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

    graph_root_nodes = [BOOK_ROOT_NODE_ID]

    for root_id in graph_root_nodes:
        node_depths[root_id] = 0
        node_colors[root_id] = book_root_color

        queue = [(root_id, 0)]
        head = 0
        visited_bfs_color_depth = {root_id}

        while head < len(queue):
            curr_node_id, depth = queue[head]
            head += 1

            current_parent_color = node_colors[curr_node_id]
            successors = sorted(list(G.successors(curr_node_id)))

            for i, child_id in enumerate(successors):
                if child_id not in visited_bfs_color_depth:
                    visited_bfs_color_depth.add(child_id)
                    new_depth = depth + 1
                    node_depths[child_id] = new_depth

                    if curr_node_id == BOOK_ROOT_NODE_ID:
                        node_colors[child_id] = section_base_colors_list[i % len(section_base_colors_list)]
                    else:
                        node_colors[child_id] = deepen_hex_color(current_parent_color)

                    queue.append((child_id, new_depth))
                elif node_depths.get(child_id, float('inf')) > depth + 1:
                    node_depths[child_id] = depth + 1
                    if curr_node_id == BOOK_ROOT_NODE_ID:
                        node_colors[child_id] = section_base_colors_list[i % len(section_base_colors_list)]
                    else:
                        node_colors[child_id] = deepen_hex_color(current_parent_color)

    # Node Positions (Layout)
    node_positions = {}
    horizontal_spacing = 2.8
    vertical_slot_height = 1.0
    vertical_tree_spacing = 1.5

    current_tree_base_y = 0.0
    max_overall_depth = max(node_depths.values()) if node_depths else 0

    memoized_layout_extents = {}

    for processing_root_id in graph_root_nodes:
        def layout_subtree(node_id, y_slot_start):
            if node_id in memoized_layout_extents:
                return memoized_layout_extents[node_id]['y_max_extent']

            children = sorted(list(G.successors(node_id)))
            node_x = node_depths.get(node_id, 0) * horizontal_spacing

            if not children:
                node_y_center = y_slot_start + vertical_slot_height / 2.0
                node_positions[node_id] = (node_x, node_y_center)

                memoized_layout_extents[node_id] = {
                    'y_center': node_y_center,
                    'y_min_extent': y_slot_start,
                    'y_max_extent': y_slot_start + vertical_slot_height
                }
                return y_slot_start + vertical_slot_height

            child_centers_y = []
            child_min_extents = []
            child_max_extents = []
            child_y_current_slot_start = y_slot_start

            for child in children:
                y_after_child_subtree = layout_subtree(child, child_y_current_slot_start)

                if child in node_positions and child in memoized_layout_extents:
                    child_centers_y.append(node_positions[child][1])
                    child_min_extents.append(memoized_layout_extents[child]['y_min_extent'])
                    child_max_extents.append(memoized_layout_extents[child]['y_max_extent'])

                child_y_current_slot_start = y_after_child_subtree

            if child_centers_y:
                parent_y_center = sum(child_centers_y) / len(child_centers_y)
            else:
                parent_y_center = y_slot_start + vertical_slot_height / 2.0

            node_positions[node_id] = (node_x, parent_y_center)

            overall_min_extent = min(child_min_extents) if child_min_extents else (parent_y_center - vertical_slot_height / 2.0)
            overall_max_extent = max(child_max_extents) if child_max_extents else (parent_y_center + vertical_slot_height / 2.0)

            memoized_layout_extents[node_id] = {
                'y_center': parent_y_center,
                'y_min_extent': overall_min_extent,
                'y_max_extent': overall_max_extent
            }
            return overall_max_extent

        tree_y_max_extent = layout_subtree(processing_root_id, current_tree_base_y)
        current_tree_base_y = tree_y_max_extent + vertical_tree_spacing

    if node_positions:
        all_y_coords = [pos[1] for pos in node_positions.values() if pos is not None]
        if all_y_coords:
            min_y_val = min(all_y_coords)
            y_shift = abs(min_y_val) + 0.5

            shifted_node_positions = {}
            for node_id_to_shift, pos_val in node_positions.items():
                if pos_val:
                    x, y = pos_val
                    shifted_node_positions[node_id_to_shift] = (x, y + y_shift)
            node_positions = shifted_node_positions
            current_tree_base_y += y_shift

    # Fix positions for any nodes without positions
    import random
    for node_id in G.nodes():
        if node_id not in node_positions or node_positions[node_id] is None:
            parents = list(G.predecessors(node_id))
            if parents:
                parent_id = parents[0]
                if parent_id in node_positions and node_positions[parent_id] is not None:
                    parent_x, parent_y = node_positions[parent_id]
                    node_depths[node_id] = node_depths.get(parent_id, 0) + 1
                    node_x = node_depths[node_id] * horizontal_spacing
                    node_y = parent_y + random.uniform(-0.5, 0.5)
                    node_positions[node_id] = (node_x, node_y)
                    node_colors[node_id] = deepen_hex_color(node_colors.get(parent_id, '#CCCCCC'))

    # Drawing
    max_x_pos = (max_overall_depth + 1) * horizontal_spacing
    max_y_pos = max(10, current_tree_base_y)

    fig, ax = plt.subplots(figsize=(max(16, max_x_pos / 1.5), max(13, max_y_pos / 1.3)))
    ax.set_xlim(-1.0, max_x_pos + 1.0)
    ax.set_ylim(-1.0, max_y_pos + 1.0)
    ax.axis('off')

    # Draw edges
    for u, v in G.edges():
        if u not in node_positions or v not in node_positions:
            continue
        if node_positions[u] is None or node_positions[v] is None:
            continue
        pos_u = node_positions[u]
        pos_v = node_positions[v]
        edge_color = node_colors.get(v, 'gray')
        cp = ConnectionPatch(
            xyA=pos_v, xyB=pos_u,
            coordsA='data', coordsB='data',
            axesA=ax, axesB=ax,
            arrowstyle="-",
            connectionstyle="arc3,rad=0.15",
            color=edge_color, linewidth=1.0,
            shrinkA=8, shrinkB=8
        )
        ax.add_patch(cp)

    # Draw nodes
    avg_char_width_approx = 0.05
    char_height_approx = 0.125
    min_box_width = 1.2
    max_box_width_for_wrap = horizontal_spacing * 0.9
    text_padding = 0.05

    for node_id in G.nodes():
        if node_id not in node_positions or node_positions[node_id] is None:
            continue
        pos = node_positions[node_id]
        label = node_labels.get(node_id, node_id)
        wrap_chars = max(30, int(max_box_width_for_wrap / avg_char_width_approx))
        wrapped_label = '\n'.join(textwrap.wrap(
            label, width=wrap_chars,
            break_long_words=True,
            fix_sentence_endings=True
        ))
        num_lines = wrapped_label.count('\n') + 1
        longest_line_len = max(len(s) for s in wrapped_label.split('\n')) if wrapped_label else 0

        box_width = max(min_box_width, longest_line_len * avg_char_width_approx + 2 * text_padding)
        box_width = min(box_width, max_box_width_for_wrap + text_padding * 0.5)

        estimated_text_block_height = num_lines * char_height_approx + (num_lines - 1) * 0.04
        box_height = estimated_text_block_height + 2 * text_padding

        node_color = node_colors.get(node_id, '#CCCCCC')
        bbox_patch = FancyBboxPatch(
            (pos[0] - box_width / 2, pos[1] - box_height / 2),
            box_width, box_height,
            boxstyle=f"round,pad={text_padding},rounding_size=0.08",
            ec=node_color, fc='white', lw=1.2
        )
        ax.add_patch(bbox_patch)
        ax.text(
            pos[0], pos[1], wrapped_label,
            ha='center', va='center', fontsize=6, color='black',
            linespacing=1.15
        )

    plt.title(book_title, fontsize=16)
    plt.gca().invert_yaxis()
    plt.tight_layout()

    # Save the figure
    if output_path is None:
        output_path = f"book-{book_title}.png"
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    print(f"High-resolution image saved as {output_path}")

    if show:
        plt.show()
    else:
        plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Visualize book content hierarchies from Mermaid diagrams"
    )
    parser.add_argument(
        "--title", "-t",
        required=True,
        help="The book title"
    )
    parser.add_argument(
        "--mermaid-file", "-m",
        help="Path to a file containing Mermaid diagram code"
    )
    parser.add_argument(
        "--generate", "-g",
        action="store_true",
        help="Generate Mermaid diagram using LLM instead of reading from file"
    )
    parser.add_argument(
        "--description", "-d",
        default="",
        help="Book description to help LLM generate better diagrams (used with --generate)"
    )
    parser.add_argument(
        "--api-key", "-k",
        help="API key for Anthropic (defaults to ANTHROPIC_API_KEY env var)"
    )
    parser.add_argument(
        "--output", "-o",
        help="Output path for the generated image"
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Don't display the plot interactively"
    )
    parser.add_argument(
        "--save-mermaid",
        help="Save the generated Mermaid code to this file (useful with --generate)"
    )

    args = parser.parse_args()

    if args.generate:
        print(f"Generating Mermaid diagram for '{args.title}' using LLM...")
        mermaid_code = generate_mermaid_from_llm(
            args.title,
            args.description,
            args.api_key
        )
        print("Mermaid diagram generated successfully.")

        if args.save_mermaid:
            with open(args.save_mermaid, 'w') as f:
                f.write(mermaid_code)
            print(f"Mermaid code saved to {args.save_mermaid}")
    elif args.mermaid_file:
        with open(args.mermaid_file, 'r') as f:
            mermaid_code = f.read()
    else:
        parser.error("Either --mermaid-file or --generate must be specified")

    visualize_mermaid_hierarchy(
        mermaid_code,
        args.title,
        output_path=args.output,
        show=not args.no_show
    )


if __name__ == '__main__':
    main()
