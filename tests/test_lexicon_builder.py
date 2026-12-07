#!/usr/bin/env python3
"""词库解析、飞键展开与只读约束单元测试。"""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import build_lexicon as bl  # noqa: E402


class LexiconBuilderTest(unittest.TestCase):
    def test_expand_syllables_with_fly(self) -> None:
        fly_map = {"qx": ["qo"], "xq": ["xo"], "wz": ["wk"]}
        res = bl.expand_syllables_with_fly(["yn", "wz"], fly_map)
        self.assertEqual(res, [("ynwz", False), ("ynwk", True)])

        res_multi = bl.expand_syllables_with_fly(["qx", "xq"], fly_map)
        codes = {c for c, _ in res_multi}
        self.assertEqual(codes, {"qxxq", "qxxo", "qoxq", "qoxo"})
        self.assertEqual([c for c, is_fly in res_multi if not is_fly], ["qxxq"])

    def test_dynamic_fly_rule_parsing_no_hardcoding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp)
            (d / "moran.yaml").write_text(
                "algebra:\n"
                "  user_sentence_top:\n"
                "    __append:\n"
                "      __patch:\n"
                "        - moran_defs:/fly/ab_cd\n"
                "        # - moran_defs:/fly/disabled_rule\n"
                "  user_sentence_bottom:\n",
                encoding="utf-8",
            )
            (d / "moran_defs.yaml").write_text(
                "fly:\n"
                "  ab_cd:\n"
                "    __append:\n"
                "      - derive/ab;/cd;/\n"
                "  disabled_rule:\n"
                "    __append:\n"
                "      - derive/ef;/gh;/\n",
                encoding="utf-8",
            )
            rules = bl.parse_enabled_fly_rules(d)
            self.assertEqual(rules, [("ab", "cd")])

    def test_end_to_end_synthetic_build_and_readonly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp)
            (d / "moran.yaml").write_text(
                "algebra:\n"
                "  user_sentence_top:\n"
                "    __append:\n"
                "      __patch:\n"
                "        - moran_defs:/fly/wz_wk\n"
                "  user_sentence_bottom:\n",
                encoding="utf-8",
            )
            (d / "moran_defs.yaml").write_text(
                "fly:\n"
                "  wz_wk:\n"
                "    __append:\n"
                "      - derive/wz;/wk;/\n",
                encoding="utf-8",
            )
            (d / "moran_fixed_simp.dict.yaml").write_text(
                "---\nname: fixed\ncolumns:\n  - text\n  - code\n...\n"
                "我\tw\n"
                "是\tu\n"
                "就是\tje\n"
                "一些\tyxx\n"
                "阿\taae\n"  # 单字三码音形，必须跳过
                "位\twz\n",
                encoding="utf-8",
            )
            (d / "moran.base.dict.yaml").write_text(
                "---\nname: base\ncolumns:\n  - text\n  - code\n  - weight\n...\n"
                "就是\tjq;yj ui;op\t600000\n"
                "因为\tyn;kd wz;dd\t470000\n"
                "一些\tyi;aa xx;ec\t260000\n",
                encoding="utf-8",
            )
            (d / "moran.words.dict.yaml").write_text(
                "---\nname: words\ncolumns:\n  - text\n  - weight\n  - code\n...\n"
                "因为是\t10\n",
                encoding="utf-8",
            )

            before_files = sorted(p.name for p in d.iterdir())
            lex = bl.build_lexicon(d)
            after_files = sorted(p.name for p in d.iterdir())
            self.assertEqual(before_files, after_files)

            self.assertEqual(lex["singles"]["w"], ["我"])
            self.assertEqual(lex["singles"]["u"], ["是"])

            idx = {e[0]: [w[0] for w in e[1]] for e in lex["entries"]}
            self.assertIn("就是", idx["je"])
            self.assertIn("就是", idx["jqui"])
            self.assertIn("一些", idx["yxx"])
            self.assertIn("因为", idx["ynwz"])
            self.assertIn("因为", idx["ynwk"])
            self.assertIn("位", idx["wk"])
            self.assertNotIn("aae", idx)

    def test_real_upstream_snapshot_rules_and_entries(self) -> None:
        upstream = ROOT / "data" / "upstream"
        if not upstream.exists():
            self.skipTest("upstream snapshot not present")
        rules = bl.parse_enabled_fly_rules(upstream)
        self.assertEqual(rules, [("qx", "qo"), ("xq", "xo"), ("wz", "wk")])


if __name__ == "__main__":
    unittest.main()
