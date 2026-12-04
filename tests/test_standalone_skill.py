"""Self-contained unit tests for the standalone alisa-video-pipeline skill bundle."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import tempfile
import unittest

SKILL_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = SKILL_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fetch_reel
import keyframe_step
import minimax_h3_workflow
import run_e2e
import wan_animate2_workflow


class StandaloneSkillTests(unittest.TestCase):
    def test_bundled_assets_exist_inside_skill_root(self) -> None:
        self.assertTrue(keyframe_step.DEFAULT_CANONICAL_REF.exists())
        self.assertTrue(run_e2e.DEFAULT_WAIST_UP_REF.exists())
        # Must live inside SKILL_ROOT (zero reliance on external project_alisa paths)
        self.assertTrue(keyframe_step.DEFAULT_CANONICAL_REF.is_relative_to(SKILL_ROOT))
        self.assertTrue(run_e2e.DEFAULT_WAIST_UP_REF.is_relative_to(SKILL_ROOT))

    def test_instagram_reel_slug_and_ytdlp_command(self) -> None:
        slug = fetch_reel.extract_reel_slug("https://www.instagram.com/reel/CxYz123AbC/?igsh=foo")
        self.assertEqual(slug, "ig_CxYz123AbC")

        cmd = fetch_reel.build_ytdlp_cmd(
            "https://www.instagram.com/reel/CxYz123AbC/",
            Path("/tmp/reel.mp4"),
            cookies_file=Path("/tmp/cookies.txt"),
        )
        self.assertEqual(cmd[0], "yt-dlp")
        self.assertIn("--cookies", cmd)
        self.assertIn("/tmp/cookies.txt", cmd)
        self.assertEqual(cmd[-1], "https://www.instagram.com/reel/CxYz123AbC/")

        with self.assertRaises(ValueError):
            fetch_reel.fetch_reel_from_url("not-a-url", Path("/tmp"))

    def test_edit_notes_support_clothes_hairstyle_and_legacy_outfit_alias(self) -> None:
        prompt = keyframe_step.build_keyframe_edit_prompt(
            ["change the top to pastel blue", "style her hair in a high ponytail"],
            outfit_note="add small silver hoop earrings",
        )
        self.assertIn("change the top to pastel blue", prompt)
        self.assertIn("style her hair in a high ponytail", prompt)
        self.assertIn("add small silver hoop earrings", prompt)

    def test_dry_run_with_instagram_url_and_auto_job_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            rc = run_e2e.main(
                [
                    "--url",
                    "https://www.instagram.com/reel/DEMO9988/",
                    "--gpu",
                    "G4",
                    "--segments",
                    "2",
                    "--edit-note",
                    "change the top to pastel blue",
                    "--edit-note",
                    "hair in a loose ponytail",
                    "--colab-auth",
                    "adc",
                    "--session",
                    "grok-bot-sess",
                    "--out-dir",
                    str(out_dir),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)

    def test_workflows_and_remote_worker_parse_cleanly(self) -> None:
        for script in SCRIPTS_DIR.glob("*.py"):
            ast.parse(script.read_text(encoding="utf-8"), filename=str(script))

        wan_cfg = wan_animate2_workflow.WanAnimate2JobConfig(
            job_id="standalone_wan",
            reference_image="kf.png",
            driving_video="v.mp4",
            character_background_prompt="alisa",
            motion_prompt="smiling",
        )
        self.assertIn("901", wan_animate2_workflow.build_wan_animate2_prompt(wan_cfg))

        h3_cfg = minimax_h3_workflow.MiniMaxH3RecastJobConfig(
            job_id="standalone_h3",
            reference_images=["a.png"],
            driving_video="v.mp4",
        )
        self.assertIn("61", minimax_h3_workflow.build_minimax_h3_recast_prompt(h3_cfg))


if __name__ == "__main__":
    unittest.main()
