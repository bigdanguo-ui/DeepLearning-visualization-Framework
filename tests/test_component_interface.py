from __future__ import annotations

import unittest

from model.components.interface import ComponentStructure, StructureSection


class ComponentInterfaceMetadataTests(unittest.TestCase):
    def test_component_structure_exports_json_friendly_sections(self) -> None:
        structure = ComponentStructure(
            sections=(
                StructureSection(
                    name="point embedding",
                    role="embedding",
                    params=("d_model", "point_embed_hidden_dim"),
                    description="query point projection",
                ),
                StructureSection(
                    name="processor blocks",
                    role="backbone",
                    params=("depth", "heads"),
                    repeat_from="depth",
                ),
            )
        )

        self.assertEqual(
            {
                "sections": [
                    {
                        "name": "point embedding",
                        "role": "embedding",
                        "params": ["d_model", "point_embed_hidden_dim"],
                        "repeat_from": None,
                        "description": "query point projection",
                    },
                    {
                        "name": "processor blocks",
                        "role": "backbone",
                        "params": ["depth", "heads"],
                        "repeat_from": "depth",
                        "description": "",
                    },
                ]
            },
            structure.to_json(),
        )


if __name__ == "__main__":
    unittest.main()
