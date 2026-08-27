from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt

from scripts.plot_trimer_anchored_context_ranking import (
    SVG_NS,
    save_powerpoint_editable_svg,
)


class PowerPointEditableSvgTests(unittest.TestCase):
    def test_export_uses_ungroupable_vector_objects_and_live_text(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1], marker="o")
        ax.set_title("Editable title")

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "figure.svg"
            save_powerpoint_editable_svg(fig, output_path)
            root = ET.parse(output_path).getroot()

        plt.close(fig)
        self.assertFalse(list(root.iter(f"{{{SVG_NS}}}use")))
        self.assertFalse(list(root.iter(f"{{{SVG_NS}}}clipPath")))
        self.assertFalse(list(root.iter(f"{{{SVG_NS}}}image")))
        self.assertFalse(list(root.iter(f"{{{SVG_NS}}}g")))

        text_nodes = list(root.iter(f"{{{SVG_NS}}}text"))
        self.assertTrue(text_nodes)
        self.assertTrue(all(node.get("font-family") == "Arial" for node in text_nodes))
        self.assertIn("Editable title", {node.text for node in text_nodes})


if __name__ == "__main__":
    unittest.main()
