import json
import os
import re


def parse_cells(script_path):
    """Parse script Python dengan cell markers (# %%) menjadi list cell notebook.

    Mendukung:
    - # %% [markdown] untuk cell markdown
    - # %% untuk cell code
    - Markdown content ditulis dalam """ """ atau # prefixed lines
    """
    with open(script_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    cells = []
    current_cell_type = None
    current_cell_lines = []

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Deteksi cell marker
        if stripped == "# %% [markdown]":
            # Simpan cell sebelumnya jika ada
            if current_cell_type is not None and current_cell_lines:
                cells.append({
                    "cell_type": current_cell_type,
                    "source": current_cell_lines
                })
            current_cell_type = "markdown"
            current_cell_lines = []
            i += 1
            continue

        elif stripped == "# %%":
            # Simpan cell sebelumnya jika ada
            if current_cell_type is not None and current_cell_lines:
                cells.append({
                    "cell_type": current_cell_type,
                    "source": current_cell_lines
                })
            current_cell_type = "code"
            current_cell_lines = []
            i += 1
            continue

        # Kumpulkan konten cell
        if current_cell_type == "markdown":
            # Untuk markdown: strip "# " prefix atau handle """ blocks
            if stripped.startswith('"""') or stripped.startswith("'''"):
                # Block string - ambil semua baris sampai closing """
                quote = stripped[:3]
                # Baris pertama setelah opening """
                first_line = stripped[3:]
                if first_line.endswith(quote):
                    # Single line docstring
                    content = first_line[:-3]
                    if content:
                        current_cell_lines.append(content + "\n")
                else:
                    # Multi-line docstring
                    if first_line:
                        current_cell_lines.append(first_line + "\n")
                    i += 1
                    while i < len(lines):
                        inner = lines[i].rstrip("\n")
                        if inner.strip().endswith(quote):
                            # Closing quote
                            content = inner.strip()[:-3]
                            if content:
                                current_cell_lines.append(content + "\n")
                            break
                        else:
                            # Hapus indentasi untuk markdown
                            current_cell_lines.append(inner.lstrip() + "\n")
                        i += 1
            elif stripped.startswith("#"):
                # Comment line - hapus "# " prefix
                content = stripped[1:]
                if content.startswith(" "):
                    content = content[1:]
                current_cell_lines.append(content + "\n")
            elif stripped == "":
                current_cell_lines.append("\n")
            else:
                # Bukan comment, mungkin akhir dari markdown block
                pass

        elif current_cell_type == "code":
            # Untuk code: simpan apa adanya
            current_cell_lines.append(line)

        i += 1

    # Simpan cell terakhir
    if current_cell_type is not None and current_cell_lines:
        cells.append({
            "cell_type": current_cell_type,
            "source": current_cell_lines
        })

    return cells


def clean_cell_source(cell_type, source_lines):
    """Bersihkan source cell dari baris kosong berlebih di awal/akhir."""
    if not source_lines:
        return []

    # Hapus baris kosong di awal
    while source_lines and source_lines[0].strip() == "":
        source_lines.pop(0)

    # Hapus baris kosong di akhir
    while source_lines and source_lines[-1].strip() == "":
        source_lines.pop()

    return source_lines


def create_notebook(script_path, notebook_path):
    """Buat file .ipynb dari script Python dengan cell markers."""
    parsed_cells = parse_cells(script_path)

    notebook_cells = []
    for cell in parsed_cells:
        cell_type = cell["cell_type"]
        source = clean_cell_source(cell_type, cell["source"])

        if not source:
            continue

        if cell_type == "markdown":
            notebook_cells.append({
                "cell_type": "markdown",
                "metadata": {},
                "source": source
            })
        else:
            notebook_cells.append({
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": source
            })

    notebook = {
        "cells": notebook_cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "provenance": [],
                "gpuType": "T4"
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.12"
            },
            "gpuClass": {
                "displayName": "T4",
                "memorySize": "16 GB"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 0
    }

    with open(notebook_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1, ensure_ascii=False)

    print(f"Notebook berhasil di-generate: {notebook_path}")
    print(f"Total cells: {len(notebook_cells)}")
    for i, cell in enumerate(notebook_cells):
        cell_type = cell["cell_type"]
        lines = len(cell["source"])
        preview = cell["source"][0][:60].strip() if cell["source"] else "(kosong)"
        print(f"  [{i+1}] {cell_type:8s} | {lines:3d} baris | {preview}...")


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    script_file = os.path.join(current_dir, "train_script.py")
    notebook_file = os.path.join(current_dir, "train_snapcal.ipynb")

    if os.path.exists(script_file):
        create_notebook(script_file, notebook_file)
    else:
        print(f"Error: {script_file} tidak ditemukan.")
