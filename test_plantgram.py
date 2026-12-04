import os
import sys
import unittest
from unittest.mock import MagicMock, patch

for _mod in (
    "cloudinary",
    "cloudinary.uploader",
    "cv2",
    "numpy",
    "PIL",
    "PIL.Image",
    "PIL.ImageDraw",
    "PIL.ImageEnhance",
    "PIL.ImageFilter",
):
    if _mod not in sys.modules:
        try:
            __import__(_mod)
        except ImportError:
            sys.modules[_mod] = MagicMock()

import main as plantgram


class TestPlantgram(unittest.TestCase):
    def test_limit_hashtags_caps_at_30(self):
        tags = " ".join(f"#tag{i}" for i in range(40))
        out = plantgram.limit_hashtags(f"Hello {tags}")
        self.assertEqual(len([w for w in out.split() if w.startswith("#")]), 30)

    def test_extract_image_id_unsplash_and_pexels(self):
        self.assertEqual(
            plantgram.extract_image_id("https://images.unsplash.com/photo-1519836627919?auto=format"),
            "photo-1519836627919",
        )
        self.assertEqual(
            plantgram.extract_image_id("https://images.pexels.com/photos/7959572/pexels-photo-7959572.jpeg"),
            "pexels-photo-7959572",
        )
        self.assertEqual(
            plantgram.extract_image_id("https://cdn.pixabay.com/photo/2020/04/12/123456_1280.jpg"),
            "pixabay-123456",
        )
        self.assertEqual(
            plantgram.extract_image_id("https://inaturalist-open-data.s3.amazonaws.com/photos/987654/large.jpg"),
            "inat-987654",
        )

    def test_score_image_candidate_prefers_4_5_portrait_and_likes(self):
        portrait_popular = {"width": 1080, "height": 1350, "likes": 1200, "description": "sunlight monstera leaf"}
        landscape_plain = {"width": 1920, "height": 1080, "likes": 10, "description": "plant"}
        self.assertGreater(
            plantgram.score_image_candidate(portrait_popular),
            plantgram.score_image_candidate(landscape_plain),
        )

    @patch("main.requests.get")
    def test_fetch_inaturalist_candidates(self, mock_get):
        mock_resp = MagicMock(status_code=200)
        mock_resp.json.return_value = {
            "results": [{
                "faves_count": 5,
                "photos": [{"id": 555111, "url": "https://static.inaturalist.org/photos/555111/medium.jpg"}],
            }]
        }
        mock_get.return_value = mock_resp
        with patch("main.is_duplicate_image", return_value=False):
            cands = plantgram.fetch_inaturalist_candidates("Monstera")
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0]["history_id"], "inat-555111")
        self.assertIn("large.jpg", cands[0]["url"])

    @patch("main.requests.get")
    def test_ensure_long_lived_ig_token_permanent_page_token(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"data": {"is_valid": True, "expires_at": 0}}
        mock_get.return_value = mock_resp

        with patch.object(plantgram, "ACCESS_TOKEN", "perm_tok"):
            tok = plantgram.ensure_long_lived_ig_token()
            self.assertEqual(tok, "perm_tok")

    @patch("main.requests.get")
    def test_ensure_long_lived_ig_token_exchanges_for_permanent_page_token(self, mock_get):
        dbg_resp = MagicMock()
        dbg_resp.json.return_value = {"data": {"is_valid": True, "expires_at": 1000}}

        ex_resp = MagicMock()
        ex_resp.json.return_value = {"access_token": "long_user_tok"}

        pages_resp = MagicMock()
        pages_resp.json.return_value = {
            "data": [{
                "id": "page_1",
                "name": "Plantgram",
                "access_token": "perm_page_tok",
                "instagram_business_account": {"id": "ig_123"},
            }]
        }
        mock_get.side_effect = [dbg_resp, ex_resp, pages_resp]

        with patch.object(plantgram, "ACCESS_TOKEN", "short_tok"), \
             patch.object(plantgram, "IG_USER_ID", "ig_123"), \
             patch.dict(os.environ, {"FB_APP_ID": "app1", "FB_APP_SECRET": "sec1"}), \
             patch("main._persist_env_var"):
            tok = plantgram.ensure_long_lived_ig_token()
            self.assertEqual(tok, "perm_page_tok")

    @patch("main.requests.get")
    def test_ensure_long_lived_ig_token_fails_fast_on_subcode_460(self, mock_get):
        dbg_resp = MagicMock()
        dbg_resp.json.return_value = {
            "data": {
                "is_valid": False,
                "error": {"code": 190, "subcode": 460, "message": "Session invalidated"},
            }
        }
        mock_get.return_value = dbg_resp

        with patch.object(plantgram, "ACCESS_TOKEN", "EAA_revoked_token_123456"), \
             patch.dict(os.environ, {"FB_APP_ID": "app1", "FB_APP_SECRET": "supersecret_999", "IG_USER_TOKEN": ""}):
            with self.assertRaises(RuntimeError) as ctx:
                plantgram.ensure_long_lived_ig_token(fail_on_invalid=True)
            err_msg = str(ctx.exception)
            self.assertIn("subcode=460", err_msg)
            self.assertIn("System User", err_msg)
            self.assertNotIn("EAA_revoked_token_123456", err_msg)
            self.assertNotIn("supersecret_999", err_msg)

    @patch("main.requests.get")
    def test_ensure_long_lived_ig_token_recovers_via_user_token(self, mock_get):
        dbg_resp = MagicMock()
        dbg_resp.json.return_value = {"data": {"is_valid": False, "error": {"code": 190}}}
        ex_resp = MagicMock()
        ex_resp.json.return_value = {"access_token": "long_user_tok_new"}
        pages_resp = MagicMock()
        pages_resp.json.return_value = {
            "data": [{
                "id": "page_1",
                "name": "Plantgram",
                "access_token": "recovered_page_tok",
                "instagram_business_account": {"id": "17841400001234567"},
            }]
        }
        mock_get.side_effect = [dbg_resp, ex_resp, pages_resp]

        with patch.object(plantgram, "ACCESS_TOKEN", "old_bad_tok"), \
             patch.object(plantgram, "IG_USER_ID", "17841400001234567"), \
             patch.dict(os.environ, {"FB_APP_ID": "app1", "FB_APP_SECRET": "sec1", "IG_USER_TOKEN": "good_user_tok"}), \
             patch("main._persist_env_var"):
            tok = plantgram.ensure_long_lived_ig_token(fail_on_invalid=True)
            self.assertEqual(tok, "recovered_page_tok")

    @patch("main.requests.get")
    def test_ensure_long_lived_ig_token_supports_instagram_login_token(self, mock_get):
        me_resp = MagicMock()
        me_resp.json.return_value = {"id": "17841400001234567", "username": "blurry_plant_love"}
        mock_get.return_value = me_resp

        with patch.object(plantgram, "ACCESS_TOKEN", "IGQWR_sample_token"):
            tok = plantgram.ensure_long_lived_ig_token(fail_on_invalid=True)
            self.assertEqual(tok, "IGQWR_sample_token")
            called_url = mock_get.call_args[0][0]
            self.assertTrue(called_url.startswith("https://graph.instagram.com/v22.0/me"))

    def test_persist_env_var_skips_in_github_actions(self):
        with patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}), \
             patch("os.path.exists") as mock_exists:
            plantgram._persist_env_var("IG_ACCESS_TOKEN", "should_not_write")
            mock_exists.assert_not_called()

    def test_redact_secrets_masks_tokens(self):
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "AIzaSecretValue12345"}):
            self.assertEqual(
                plantgram._redact_secrets("failed key=AIzaSecretValue12345!"),
                "failed key=***!",
            )

    def test_score_image_candidate_source_balance_and_species_match(self):
        unsplash_editorial = {
            "source": "unsplash",
            "width": 1600,
            "height": 2000,
            "likes": 250,
            "description": "sunlit monstera deliciosa fenestrated leaf in ceramic pot",
        }
        pixabay_inflated = {
            "source": "pixabay",
            "width": 1280,
            "height": 850,
            "likes": 5000,
            "description": "green leaf garden background",
        }
        self.assertGreater(
            plantgram.score_image_candidate(unsplash_editorial, plant_name="Monstera deliciosa"),
            plantgram.score_image_candidate(pixabay_inflated, plant_name="Monstera deliciosa"),
        )

    def test_build_diverse_shortlist_balances_sources(self):
        cands = [
            {"source": "pixabay", "history_id": f"px-{i}", "score": 90 - i} for i in range(6)
        ] + [
            {"source": "unsplash", "history_id": f"un-{i}", "score": 80 - i} for i in range(5)
        ] + [
            {"source": "pexels", "history_id": f"pe-{i}", "score": 75 - i} for i in range(4)
        ]
        shortlist = plantgram._build_diverse_shortlist(cands, limit=9)
        self.assertEqual(len(shortlist), 9)
        sources = [c["source"] for c in shortlist]
        self.assertEqual(sources.count("unsplash"), 4)
        self.assertEqual(sources.count("pexels"), 3)
        self.assertEqual(sources.count("pixabay"), 2)

    @patch("main.build_numbered_contact_sheet", return_value="/tmp/mock_sheet.jpg")
    @patch("main.ChatGoogleGenerativeAI.invoke")
    def test_pick_best_image_with_vision_rejects_watermarked_candidate(self, mock_invoke, _mock_sheet):
        mock_invoke.return_value = plantgram._GeminiResponse(
            content="""```json
            {
              "scores": [
                {
                  "index": 1,
                  "visual_wow": 9.8,
                  "subject_purity": 9.0,
                  "species_match": 9.5,
                  "composition_4x5": 9.0,
                  "has_watermark_or_text": true,
                  "has_people_or_clutter": false,
                  "detected_plant_name": "Monstera deliciosa",
                  "visual_notes": "Has big logo watermark"
                },
                {
                  "index": 2,
                  "visual_wow": 8.9,
                  "subject_purity": 9.2,
                  "species_match": 8.8,
                  "composition_4x5": 9.1,
                  "has_watermark_or_text": false,
                  "has_people_or_clutter": false,
                  "detected_plant_name": "Monstera adansonii",
                  "visual_notes": "Golden morning window light on velvety leaves"
                }
              ],
              "best_index": 2,
              "reason": "Clean sunlit editorial shot with zero watermark."
            }
            ```""",
            model_used="models/gemini-2.5-flash",
        )
        cands = [
            {"source": "pixabay", "local_path": "a.jpg"},
            {"source": "unsplash", "local_path": "b.jpg"},
        ]
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "test_key_123456"}):
            winner = plantgram.pick_best_image_with_vision(cands, "Monstera deliciosa")
        self.assertEqual(winner["winner_idx"], 1)
        self.assertEqual(winner["detected_plant_name"], "Monstera adansonii")
        self.assertEqual(winner["model_used"], "models/gemini-2.5-flash")
        self.assertFalse(winner["has_watermark_or_text"])

    @patch("main.save_image_to_history")
    @patch("main._evaluate_plant_pool")
    def test_select_amazing_plant_photo_retries_when_below_bar(self, mock_eval, mock_save):
        weak = {
            "candidate": {"url": "https://ex/weak.jpg", "local_path": "w.jpg", "source": "pixabay", "history_id": "px-1", "combined_score": 55.0, "tech_score": 60.0},
            "plant_name": "Calathea",
            "visual_notes": "Flat dim photo",
            "vision_score": 5.8,
            "visual_wow": 5.5,
            "model_used": "models/gemini-2.5-flash",
        }
        stunner = {
            "candidate": {"url": "https://ex/wow.jpg", "local_path": "s.jpg", "source": "unsplash", "history_id": "un-9", "combined_score": 88.0, "tech_score": 90.0},
            "plant_name": "Fiddle Leaf Fig",
            "visual_notes": "Warm golden hour beam on glossy leaves",
            "vision_score": 8.9,
            "visual_wow": 9.2,
            "model_used": "models/gemini-2.5-flash",
        }
        mock_eval.side_effect = [weak, stunner]
        url, local_path, source, verified_plant, notes = plantgram.select_amazing_plant_photo("Calathea", max_species_attempts=2)
        self.assertEqual(url, "https://ex/wow.jpg")
        self.assertEqual(local_path, "s.jpg")
        self.assertEqual(source, "unsplash")
        self.assertEqual(verified_plant, "Fiddle Leaf Fig")
        self.assertIn("golden hour", notes)
        mock_save.assert_called_once_with("un-9")

    @patch("main.requests.post")
    def test_gemini_invoke_skips_thought_parts_and_falls_back(self, mock_post):
        r404 = MagicMock(status_code=404, text="not found")
        r200 = MagicMock(status_code=200)
        r200.json.return_value = {
            "candidates": [{
                "content": {
                    "parts": [
                        {"text": "internal chain of thought", "thought": True},
                        {"text": '{"ok": true}'},
                    ]
                }
            }]
        }
        mock_post.side_effect = [r404, r200]
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "test_key_123456"}):
            client = plantgram.ChatGoogleGenerativeAI(model="models/gemini-3.5-flash")
            res = client.invoke([plantgram.HumanMessage("hi")], response_mime_type="application/json")
        self.assertEqual(res.content, '{"ok": true}')
        self.assertEqual(res.model_used, "models/gemini-2.5-flash")

    def test_plant_list_has_no_ambiguous_bare_nouns(self):
        ambiguous = {"Spider", "Air", "Swiss Cheese", "Lipstick", "Banana", "Zebra", "Panda", "Ghost", "Ice", "Cast Iron", "Prayer", "Nerve", "Money", "Jade", "Friendship", "Ti"}
        self.assertFalse(ambiguous.intersection(set(plantgram.PLANT_LIST)))

    def test_dual_key_history_and_record_published_history_dedupes(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            hfile = os.path.join(tmp, "history.txt")
            cand = {
                "history_id": "unsplash-rnoCD2dspdg",
                "url": "https://images.unsplash.com/photo-1610017026733-9da8ad7a2639?w=1600",
            }
            keys = plantgram.candidate_history_keys(cand)
            self.assertEqual(keys, ["unsplash-rnoCD2dspdg", "photo-1610017026733"])
            self.assertFalse(plantgram.is_candidate_in_history(cand, history_file=hfile))

            written = plantgram.record_published_history(
                keys,
                plant_name="Variegated Monstera",
                dhash="0f0f0f0f0f0f0f0f",
                history_file=hfile,
            )
            self.assertIn("unsplash-rnoCD2dspdg", written)
            self.assertIn("photo-1610017026733", written)
            self.assertIn("dhash:0f0f0f0f0f0f0f0f", written)
            self.assertIn("plant:variegated monstera", written)

            # Both old photo- URL ID and new unsplash- API ID are blocked (case-insensitive)
            self.assertTrue(plantgram.is_candidate_in_history({"url": "https://images.unsplash.com/photo-1610017026733"}, history_file=hfile))
            self.assertTrue(plantgram.is_candidate_in_history({"history_id": "UNSPLASH-RNOCD2DSPDG"}, history_file=hfile))

            # Re-recording same IDs does not duplicate ID or dHash lines
            written2 = plantgram.record_published_history(keys, dhash="0f0f0f0f0f0f0f0f", history_file=hfile)
            self.assertEqual(written2, [])

    def test_visual_dhash_duplicate_detection_within_hamming_threshold(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            hfile = os.path.join(tmp, "history.txt")
            plantgram.record_published_history([], dhash="0000000000000000", history_file=hfile)
            # Exact match (0 bits) and near-identical re-encode (2 bits flipped) are blocked
            self.assertTrue(plantgram.is_duplicate_visual_hash("", history_file=hfile, precomputed_hash="0000000000000000"))
            self.assertTrue(plantgram.is_duplicate_visual_hash("", history_file=hfile, precomputed_hash="0000000000000003"))
            # Different photo (many bits flipped) is allowed
            self.assertFalse(plantgram.is_duplicate_visual_hash("", history_file=hfile, precomputed_hash="ffffffff00000000"))

    def test_choose_next_plant_skips_recently_posted_plants(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            hfile = os.path.join(tmp, "history.txt")
            target = plantgram.PLANT_LIST[0]
            with open(hfile, "w", encoding="utf-8") as f:
                for p in plantgram.PLANT_LIST[1:]:
                    f.write(f"plant:{p.lower()}\n")
            picked = plantgram.choose_next_plant(history_file=hfile, cooldown=len(plantgram.PLANT_LIST))
            self.assertEqual(picked, target)

    @patch("main.ChatGoogleGenerativeAI.invoke")
    def test_generate_info_comment_strips_markdown_and_urls(self, mock_invoke):
        mock_invoke.return_value = plantgram._GeminiResponse(
            content="**🌿 Botanical Quick Guide:** Peace Lily (`Spathiphyllum`)\n\n• Light: Medium indirect\nRead more at https://example.com/guide",
            model_used="models/gemini-3.5-flash",
        )
        out = plantgram.generate_info_comment("Peace Lily", visual_notes="White spathe against dark green leaves")
        self.assertNotIn("**", out)
        self.assertNotIn("`", out)
        self.assertNotIn("https://", out)
        self.assertIn("Peace Lily", out)
        self.assertIn("Medium indirect", out)

    @patch("main.time.sleep")
    @patch("main.requests.post")
    def test_post_first_comment_posts_retries_and_handles_missing_scope(self, mock_post, _mock_sleep):
        # 1. Transient 9007 then 200 success
        r_transient = MagicMock(status_code=400, text='{"error":{"code":9007}}')
        r_transient.json.return_value = {"error": {"code": 9007, "message": "Media ID is not available"}}
        r_ok = MagicMock(status_code=200)
        r_ok.json.return_value = {"id": "comment_999"}
        mock_post.side_effect = [r_transient, r_ok]
        with patch.object(plantgram, "ACCESS_TOKEN", "EAA_secret_tok_12345"):
            res = plantgram.post_first_comment("179000111", "🌿 Guide text", initial_delay=0)
        self.assertEqual(res.get("id"), "comment_999")
        self.assertIn("/179000111/comments", mock_post.call_args[0][0])

        # 2. Missing permission (code 10) is non-fatal
        r_perm = MagicMock(status_code=400, text="permission denied")
        r_perm.json.return_value = {"error": {"code": 10, "message": "Application does not have permission for this action"}}
        mock_post.side_effect = [r_perm]
        with patch.object(plantgram, "ACCESS_TOKEN", "EAA_secret_tok_12345"):
            res_skip = plantgram.post_first_comment("179000111", "🌿 Guide text", initial_delay=0)
        self.assertTrue(res_skip.get("skipped"))
        self.assertEqual(res_skip.get("reason"), "missing_permission")


if __name__ == "__main__":
    unittest.main()
