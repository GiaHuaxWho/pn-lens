"""Test phần parser của img-search.py (không gọi mạng). Chạy: python -X utf8 test_img_search.py"""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
spec = importlib.util.spec_from_file_location("img_search", Path(__file__).with_name("img-search.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


KEY_FIXTURE = "769bb33719bd18cf4c61e3b5f2d54a1de2f16774"


class FakeCtx:
    def __init__(self, cookies=()):
        self.jar = list(cookies)

    def cookies(self):
        return self.jar

    def clear_cookies(self):
        self.jar = []

    def add_cookies(self, rows):
        self.jar.extend(rows)


class TestCookieFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        for k, v in (("PROFILES", root), ("OUT_ROOT", root), ("STATE_FILE", root / "_state.json")):
            p = mock.patch.object(m.sites, k, v)
            p.start()
            self.addCleanup(p.stop)
        rows = [".taobao.com\tTRUE\t/\tTRUE\t0\tunb\tSECRET1", "#HttpOnly_.taobao.com\tTRUE\t/\tFALSE\t9999999999\tcookie2\tSECRET2",
                ".taobao.com\tTRUE\t/\tFALSE\t5\told\tx", ".evil.test\tTRUE\t/\tFALSE\t0\tbad\tx",
                ".nottaobao.com\tTRUE\t/\tFALSE\t0\tbad2\tx", ".taobao.com\tTRUE\t/\tFALSE\t0\tx5sec\tx", "dòng hỏng"]
        self.file = root / "cookies-taobao.txt"
        self.file.write_text("# Netscape HTTP Cookie File\n" + "\n".join(rows), encoding="utf-8")

    def test_read_filters(self):
        ck = {c["name"]: c for c in m.sites.read_cookies("taobao")}
        self.assertEqual(set(ck), {"unb", "cookie2"})
        self.assertTrue(ck["cookie2"]["httpOnly"])
        self.assertEqual(ck["unb"]["expires"], -1)
        self.assertEqual(m.sites.read_cookies("douyin"), [])

    def test_import_replaces_then_only_fills_missing(self):
        ctx = FakeCtx([{"name": "unb", "value": "phien-cu", "domain": ".taobao.com"}])
        with mock.patch.object(m.sites, "log") as lg:
            self.assertEqual(m.sites.import_cookies(ctx, "taobao"), 2)
            self.assertNotIn("SECRET", str(lg.call_args_list))
        self.assertNotIn("SECRET", m.sites.STATE_FILE.read_text(encoding="utf-8"))
        ctx.jar = [{"name": "cookie2", "value": "trang-lam-moi", "domain": ".taobao.com"}]
        self.assertEqual(m.sites.import_cookies(ctx, "taobao"), 1)
        self.assertEqual(ctx.jar[0]["value"], "trang-lam-moi")

    def test_manual_login_wins_over_old_file(self):
        m.sites.mark_cookies("taobao", m.sites.cookie_mtime("taobao"), manual=True)
        self.assertEqual(m.sites.import_cookies(FakeCtx(), "taobao"), 0)

    def test_new_file_unlocks_once(self):
        import os
        m.sites.import_cookies(FakeCtx(), "taobao")
        m.sites.set_platform("taobao", "captcha_blocked", "x")
        self.assertIsNotNone(m.sites.skip_reason("taobao"))
        os.utime(self.file, (4e9, 4e9))
        self.assertIsNone(m.sites.skip_reason("taobao"))
        self.assertEqual(m.sites.platform_states()["taobao"]["state"], "unknown")


class Test1688(unittest.TestCase):
    def test_parse_offers(self):
        body = ('mtopjsonp1({"data":{"data":{"OFFER":{"items":[{"data":{"offerId":"973620008683","title":"真皮<b>托特包</b>",'
                '"offerPicUrl":"https://cbu01.alicdn.com/a.jpg","priceInfo":{"price":"169"}}},{"data":{"title":"quảng cáo"}}, null]}}}})')
        rows = m.sites.parse_1688_offers(body)
        self.assertEqual([(r["url"], r["title"]) for r in rows], [("https://detail.1688.com/offer/973620008683.html", "真皮托特包")])
        _, p, _ = m.classify(rows)
        self.assertEqual((p[0]["marketplace"], p[0]["price"]), ("1688", "¥169"))
        self.assertEqual(m.sites.parse_1688_offers("<html>"), [])
        self.assertEqual(m.video_id(rows[0]["url"]), "973620008683")


class TestShopVideos(unittest.TestCase):
    def test_percent_comes_from_frames_not_product_photo(self):
        v = [{"url": "https://detail.1688.com/offer/1.html", "platform": "1688", "direct_url": "https://x", "percent": 88}]
        with mock.patch("requests.get", side_effect=OSError), mock.patch.object(m, "log"):
            m.score_shop_videos(v, "a.jpg")
        self.assertIsNone(v[0]["percent"])
        self.assertEqual(len(m.rank_links([dict(v[0])], [])[0]), 1)
        r = mock.MagicMock(status_code=200)
        r.__enter__.return_value = r
        r.iter_content.return_value = [b"x"]
        r.headers = {}
        with mock.patch("requests.get", return_value=r), mock.patch.object(m.subprocess, "run", return_value=mock.Mock(stdout="24.0")), \
                mock.patch.object(m, "verify_clip", return_value=3), mock.patch.object(m, "log"):
            m.score_shop_videos(v, "a.jpg")
        self.assertEqual((v[0]["percent"], v[0]["duration"]), (3, 24))
        v[0]["title"] = "Túi tote Polene Cyme"
        self.assertEqual(m.rank_links(v, ["polene cyme"])[0], [])


class TestClassify(unittest.TestCase):
    def test_video_platforms(self):
        self.assertEqual(m.video_platform("https://www.tiktok.com/@a/video/123"), "tiktok")
        self.assertEqual(m.video_platform("https://www.youtube.com/shorts/abcdefghijk"), "youtube")
        self.assertIsNone(m.video_platform("https://www.youtube.com/@kenh"))
        self.assertEqual(m.video_platform("https://www.douyin.com/video/7"), "douyin")
        self.assertEqual(m.video_platform("https://www.xiaohongshu.com/explore/66aa"), "xiaohongshu")
        self.assertEqual(m.video_platform("https://in.pinterest.com/pin/123/"), "pinterest")
        self.assertIsNone(m.video_platform("https://www.instagram.com/someone/"))

    def test_classify_split_and_clean(self):
        raw = [
            {"url": "https://www.ozon.ru/product/sumka-826334150/?utm_source=yandex&x=1", "title": "Сумка кросс-боди", "source": "yandex"},
            {"url": "https://shopee.vn/tui-da-i.1.2", "title": "Túi da bò 450.000₫", "source": "bing"},
            {"url": "https://www.tiktok.com/@a/video/123", "title": "túi da", "source": "lens"},
            {"url": "https://www.freepik.com/x", "title": "stock", "source": "bing"},
            {"url": "https://blog.example.com/post", "title": "bài viết", "source": "bing"},
        ]
        v, p, o = m.classify(raw)
        self.assertEqual([x["platform"] for x in v], ["tiktok"])
        self.assertEqual(p[0]["url"], "https://www.ozon.ru/product/sumka-826334150/?x=1")
        self.assertEqual({x["marketplace"] for x in p}, {"Ozon", "Shopee"})
        self.assertEqual(next(x for x in p if x["marketplace"] == "Shopee")["price"], "450.000₫")
        self.assertEqual([x["domain"] for x in o], ["blog.example.com"])

    def test_lang(self):
        self.assertEqual(m.guess_lang("真皮手提包"), "zh")
        self.assertEqual(m.guess_lang("本革 ハンドバッグ"), "ja")
        self.assertEqual(m.guess_lang("Túi xách da bò"), "vi")
        self.assertEqual(m.guess_lang("Сумка"), "ru")


class TestKeywords(unittest.TestCase):
    def test_build_keywords_three_langs(self):
        kw = m.build_keywords([
            "Genuine cowhide leather crossbody bag metal clasp",
            "Сумка кросс-боди натуральная кожа",
            "Leather crossbody bag beige",
        ])
        self.assertIn("crossbody bag", kw["en"][0])
        self.assertIn("斜挎包", kw["zh"][0])
        self.assertTrue(kw["vi"][0].startswith("túi đeo chéo"))
        self.assertNotIn("beige", kw["en"][0])  # không ghép màu vào cụm từ khóa
        self.assertEqual(kw["video_query"], "genuine cowhide leather metal clasp crossbody bag")

    def test_detail_from_image_and_hint(self):
        attrs = {"color": [{"key": "black", "prob": 0.63}], "softness": [{"key": "soft", "prob": 0.81}], "texture": [{"key": "pebbled", "prob": 0.39}]}
        kw = m.build_keywords([("Leather tote bag", 70)], attrs)
        self.assertEqual(kw["detail_zh"], "黑色软皮托特包")  # vân da chưa đủ chắc thì không đoán
        kw = m.build_keywords([("Leather tote bag", 70)], attrs, "tote da hạt đen, mềm, nhún miệng")
        self.assertEqual(kw["detail_zh"], "黑色荔枝纹软皮褶皱托特包")
        self.assertEqual(kw["detail_en"], "black pebbled soft leather pleated tote bag")

    def test_plain_bag_drops_clasp_from_titles(self):
        attrs = {"detail": [{"key": "plain", "prob": 0.55}]}
        self.assertNotIn("锁扣", m.build_keywords(["tote bag metal clasp"], attrs)["detail_zh"])
        self.assertIn("锁扣", m.build_keywords(["tote bag"], attrs, "tote có khóa")["detail_zh"])

    def test_hint_wins_over_image(self):
        kw = m.build_keywords(["tote bag"], {"color": [{"key": "black", "prob": 0.9}]}, "túi bucket màu nâu")
        self.assertIn("棕色", kw["detail_zh"])
        self.assertIn("水桶包", kw["detail_zh"])

    def test_model_names(self):
        rows = [("Polène Cyme Tote Nano First Look", 88), ("Unboxing the Polene Cyme in Ebony", 80),
                ("Сумка Polene Wildberries 320", 75), ("Michael Kors Joan bag", 52)]
        self.assertEqual(m.model_names(rows), ["polene cyme", "michael kors"])
        self.assertEqual(m.model_names([("Сумка Polene - Wildberries", 75)]), ["polene"])
        self.assertEqual(m.model_names([("Túi tote da bò", 75)]), [])
        self.assertEqual(m.sure_name(["polene cyme", "michael kors"], rows), ["polene cyme"])
        self.assertEqual(m.sure_name(["michael kors"], rows), [])
        self.assertEqual(m.sure_name(["polene cyme"], [("Polene Cyme", 60), ("Polene Cyme", 20)]), [])
        # Hãng xuất hiện nhiều nhưng kém giống không được đứng trên hãng giống hình hơn
        many = [("Coach bag", 52)] * 9 + [("Polene Cyme", 86), ("Polène Cyme", 80), ("Polene bag", 71)]
        self.assertEqual(m.model_names(many)[0], "polene cyme")

    def test_empty_titles_fallback(self):
        kw = m.build_keywords([])
        self.assertTrue(kw["en"] and kw["zh"] and kw["vi"])


class TestBingParse(unittest.TestCase):
    def test_parse_m_attribute(self):
        html = ('<a m="{&quot;t&quot;:&quot;Leather Bag&quot;,&quot;dm&quot;:&quot;etsy.com&quot;,'
                '&quot;purl&quot;:&quot;https://www.etsy.com/listing/1/bag&quot;}">x</a>')
        rows = m.parse_bing(html, "bing")
        self.assertEqual(rows, [{"url": "https://www.etsy.com/listing/1/bag", "title": "Leather Bag", "snippet": "Leather Bag", "thumb": "", "source": "bing"}])

    def test_captcha_detect(self):
        self.assertTrue(m.is_captcha("https://www.google.com/sorry/index?x", ""))
        self.assertTrue(m.is_captcha("https://x", "Hệ thống đã phát hiện thấy lưu lượng truy cập bất thường"))
        self.assertFalse(m.is_captcha("https://www.bing.com/images/search", "Visual matches"))

    def test_quality_gate(self):
        self.assertIsNone(m.quality_gate("https://youtube.com/shorts/x", {"width": 720, "height": 1280}))
        self.assertIsNone(m.quality_gate("https://youtube.com/watch?v=x", {"width": 1920, "height": 1080}))
        self.assertIn("720p", m.quality_gate("https://youtube.com/watch?v=x", {"width": 640, "height": 360}))


class TestRank(unittest.TestCase):
    def link(self, i, pct, title="bag"):
        return {"url": f"https://www.youtube.com/watch?v=abcdefgh{i:03}", "title": title, "percent": pct, "kind": "video"}

    def test_labels_sort_and_hide(self):
        show, hide = m.rank_links([self.link(1, 55), self.link(2, 88), self.link(3, 30), self.link(4, None), self.link(5, 72)], [])
        self.assertEqual([x["match"] for x in show], ["high", "mid", "low"])
        self.assertEqual([x["percent"] for x in show], [88, 72, 55])
        self.assertEqual([x["match"] for x in hide], ["hidden", "unscored"])

    def test_name_bonus_ranks_but_keeps_percent(self):
        show, _ = m.rank_links([self.link(1, 74), self.link(2, 70, "Polène Cyme black")], ["polene cyme"])
        self.assertEqual((show[0]["percent"], show[0]["name_match"]), (70, True))

    def test_name_matched_video_never_hidden(self):
        def vid(i, pct, title):
            return self.link(i, pct, title) | {"platform": "youtube"}
        page = {"url": "https://shop/1", "title": "Polene Cyme", "percent": 12}
        show, hide = m.rank_links([vid(1, 12, "Polène Cyme try on"), vid(2, None, "Polene Cyme haul"), vid(3, 12, "Coach tote"), vid(4, 72, "tote"), page], ["polene cyme"])
        self.assertEqual([(x["percent"], x["match"], x["name_only"]) for x in show], [(72, "mid", False), (12, "low", True), (None, "low", True)])
        self.assertEqual([x["title"] for x in hide], ["Polene Cyme", "Coach tote"])
        self.assertEqual(m.pick_top([x for x in show if x["name_only"]]), [])

    def test_summary_with_unscored_video(self):
        show = [{"percent": 71, "match": "high"}, {"percent": None, "match": "low", "name_only": True}]
        self.assertIn("1 video và 0 trang bán hàng đủ giống. 1 video khớp rất cao, giống nhất 71%. Thêm 1 video trùng tên", m.summary(show, []))
        self.assertIn("Chưa có video nào", m.summary(show[1:], []))

    def test_merge_same_youtube_id(self):
        a = [{"url": "https://www.youtube.com/watch?v=abcdefghijk"}]
        self.assertEqual(len(m.merge_links(a, [{"url": "https://www.youtube.com/shorts/abcdefghijk"}])), 1)

    def test_variant_key(self):
        sha = "a" * 40
        self.assertEqual(m.variant_key(sha, True, "", "auto"), sha)
        # Cùng giá trị với test variantKey bên web (tests/production-image-search.test.ts)
        self.assertEqual(m.variant_key(sha, False, "da hạt", "auto"), KEY_FIXTURE)


class TestSites(unittest.TestCase):
    def test_douyin_json(self):
        j = {"data": [{"aweme_info": {"aweme_id": "73", "desc": "托特包", "video": {"duration": 15000, "cover": {"url_list": ["https://p/a.jpg"]}}}}, {"card": 1}]}
        rows = m.sites.parse_douyin_items(j)
        self.assertEqual((rows[0]["url"], rows[0]["duration"], rows[0]["thumb"]), ("https://www.douyin.com/video/73", 15, "https://p/a.jpg"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(m.sites.parse_douyin_items({}), [])

    def test_rednote_json_video_only(self):
        j = {"data": {"items": [{"id": "66aa", "xsec_token": "A=", "note_card": {"type": "video", "display_title": "包", "cover": {"url_default": "https://c/1.jpg"}}},
                                {"id": "66bb", "note_card": {"type": "normal"}}]}}
        rows = m.sites.parse_rednote_items(j)
        self.assertEqual([r["url"] for r in rows], ["https://www.rednote.com/explore/66aa?xsec_token=A%3D&xsec_source=pc_search"])
        self.assertEqual(m.video_platform(rows[0]["url"]), "xiaohongshu")

    def test_captcha_title(self):
        self.assertTrue(m.is_captcha("https://www.douyin.com/search/x", "", "验证码中间页"))
        self.assertTrue(m.is_captcha("https://yandex.com/x", "", "Are you not a robot?"))

    def test_taobao_hosts(self):
        self.assertTrue(m.sites.allowed_video_host("https://cloud.video.taobao.com/play/a.mp4"))
        self.assertFalse(m.sites.allowed_video_host("https://taobao.com.evil.test/a.mp4"))
        self.assertEqual(m.sites.short_item_url("https://item.taobao.com/item.htm?spm=1&id=99&x=2"), "https://item.taobao.com/item.htm?id=99")

    def test_internal_thumb_blocked(self):
        self.assertFalse(m.public_host("http://127.0.0.1:3000/x.jpg"))
        self.assertFalse(m.public_host("http://192.168.1.1/x.jpg"))

    def test_bing_video(self):
        rows = m.parse_bing_videos(['{"murl":"https://www.youtube.com/watch?v=j98_9WdE1bg","vt":"Cyme","du":"00:13"}',
                                    '{"murl":"https://www.youtube.com/watch?v=slKg6jAlwfs","vt":"Dài","du":"11:28"}', "x"])
        self.assertEqual([(r["duration"], len(r["thumbs"])) for r in rows], [(13, 4)])



import img_search_vision as vision  # noqa: E402


class TestDinoScore(unittest.TestCase):
    def test_dino_beats_clip_lookalike(self):
        # Số đo thật trên TX021: JACK ARNO đúng dáng Cyme, túi Etsy chỉ na ná (công thức cũ cho cả hai 83%).
        right = vision.combine(0.63, 0.777, 0.969, 0.678, 0.678)
        wrong = vision.combine(0.776, 0.647, 0.792, 0.568, 0.568)
        self.assertGreater(vision.to_percent(right), vision.to_percent(wrong) + 4)

    def test_fallback_without_dino(self):
        self.assertAlmostEqual(vision.combine(0.6, 0.8, 0.9), 0.5 * 0.6 + 0.35 * 0.8 + 0.15 * 0.9)

    def test_weights_and_points(self):
        self.assertAlmostEqual(vision.combine(1, 1, 1, 1, 1), 1.0)
        self.assertEqual((vision.to_percent(1.0), vision.to_percent(0.0)), (100, 0))
        marks = [vision.to_percent(i / 100) for i in range(101)]
        self.assertEqual(marks, sorted(marks))

    def test_name_match_scored_first(self):
        links = [{"url": f"https://a/{i}", "title": t, "thumbs": ["https://a/t.jpg"]} for i, t in enumerate(["Black tote", "Polène Cyme black"])]
        with mock.patch.object(m, "fetch_thumb", return_value="t.jpg"), \
                mock.patch.object(m, "run_vision", return_value={"ok": True, "dino": True, "scores": {}}) as rv, tempfile.TemporaryDirectory() as td:
            m.score_links("q.jpg", links, Path(td), names=["polene cyme"])
        self.assertEqual([x["first"] for x in rv.call_args[0][0]["items"]], [False, True])

    def test_missing_model_is_reported(self):
        link = [{"url": "https://a/b", "title": "x", "thumbs": ["https://a/t.jpg"]}]
        sc = {"percent": 60, "clip": .5, "shape": .5, "color": .5, "dino": None, "file": "t.jpg"}
        with mock.patch.object(m, "fetch_thumb", return_value="t.jpg"), \
                mock.patch.object(m, "run_vision", return_value={"ok": True, "dino": False, "scores": {"0": sc}}), tempfile.TemporaryDirectory() as td:
            self.assertIn("DINOv2", m.score_links("q.jpg", link, Path(td)) or "")
        self.assertEqual(link[0]["percent"], 60)


if __name__ == "__main__":
    unittest.main(verbosity=1)
