"""Các nguồn cần phiên đăng nhập cho img-search.py: Google Lens, Taobao, 1688, RedNote, Douyin.

Mỗi nguồn có hồ sơ Chrome riêng (_shared/data/img-search-<site>-profile). Người dùng TỰ đăng nhập hoặc tự xác minh
bằng `img-search.py --login <site>`, hoặc tự xuất cookie từ trình duyệt thường ra _shared/data/cookies-<site>.txt (Netscape);
có tệp thì tool tự nạp vào hồ sơ Chrome, khỏi cần --login. Không bao giờ in giá trị cookie. Module này không điền mật khẩu, không giải và không lách CAPTCHA: gặp trang xác minh
thì dừng, ghi trạng thái captcha_blocked / needs_login và báo người dùng.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.parse
from datetime import datetime, timedelta
from pathlib import Path

VE = Path(os.environ.get("VPC_VIDEO_EDIT_ROOT", r"D:\Work\Gemini\video-edit"))
OUT_ROOT = VE / "source-goc" / "_img-search"
STATE_FILE = OUT_ROOT / "_state.json"
PROFILES = VE / "_shared" / "data"
SITES = ("lens", "taobao", "1688", "rednote", "douyin")
SITE_NAME = {"lens": "Google Lens", "taobao": "Taobao", "1688": "1688", "rednote": "RedNote", "douyin": "Douyin"}
CAPTCHA_COOLDOWN_H = 6
SAMPLE_IMAGE = "https://www.google.com/images/branding/googlelogo/2x/googlelogo_color_272x92dp.png"
LOGIN_URLS = {
    "lens": "https://lens.google.com/uploadbyurl?hl=vi&url=" + urllib.parse.quote(SAMPLE_IMAGE, safe=""),
    "taobao": "https://login.taobao.com/",
    "1688": "https://login.1688.com/",
    "rednote": "https://www.rednote.com/explore",
    "douyin": "https://www.douyin.com/search/" + urllib.parse.quote("真皮托特包") + "?type=video",
}
# Cookie chỉ có khi đã đăng nhập thật (khách vãng lai không có).
LOGIN_COOKIES = {"taobao": {"unb"}, "1688": {"unb"}, "douyin": {"sessionid", "sessionid_ss"}}
COOKIE_DOMAINS = {"taobao": ("taobao.com", "tmall.com"), "1688": ("1688.com", "taobao.com"), "rednote": ("rednote.com", "xiaohongshu.com"),
                  "douyin": ("douyin.com",), "lens": ("google.com",)}
# Dấu "đã qua xác minh" gắn với trình duyệt đã giải nó. Không mang sang trình duyệt khác: đó là lách CAPTCHA.
CLEARANCE_COOKIES = re.compile(r"^(x5sec.*|cf_clearance|GOOGLE_ABUSE_EXEMPTION)$", re.I)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


class Blocked(Exception):
    """Trang yêu cầu người thật (CAPTCHA) hoặc đăng nhập. status: captcha_blocked | needs_login."""

    def __init__(self, status: str, message: str, site: str = ""):
        super().__init__(message)
        self.status = status
        self.message = message
        self.site = site


# ------------------------------------------------------------ trạng thái phiên

def read_state() -> dict:
    try:
        d = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def set_platform(site: str, state: str, message: str = ""):
    st = read_state()
    st.pop("lens_blocked_at", None)
    st.pop("lens_ok_at", None)
    st.setdefault("platforms", {})[site] = {
        "state": state, "message": message, "checked_at": datetime.now().isoformat(timespec="seconds")}
    write_state(st)


def write_state(st: dict):
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATE_FILE)


# ------------------------------------------------------------ cookie xuất từ trình duyệt thường

def cookie_file(site: str) -> Path:
    return PROFILES / f"cookies-{site}.txt"


def cookie_mtime(site: str) -> float:
    """Thời điểm xuất tệp cookie, 0 nếu không có tệp."""
    try:
        return cookie_file(site).stat().st_mtime
    except OSError:
        return 0.0


def read_cookies(site: str) -> list[dict]:
    """Đọc tệp Netscape thành cookie Playwright. Bỏ cookie hết hạn, sai miền và dấu đã qua CAPTCHA."""
    try:
        lines = cookie_file(site).read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except OSError:
        return []
    out = []
    for ln in lines:
        http_only = ln.startswith("#HttpOnly_")
        ln = ln[len("#HttpOnly_"):] if http_only else ln
        f = ln.split("\t")
        if ln.startswith("#") or len(f) != 7 or not f[5]:
            continue
        host = f[0].lstrip(".").lower()
        if not any(host == d or host.endswith("." + d) for d in COOKIE_DOMAINS[site]) or CLEARANCE_COOKIES.match(f[5]):
            continue
        try:
            exp = float(f[4] or 0)
        except ValueError:
            exp = 0
        if 0 < exp < time.time():
            continue
        out.append({"name": f[5], "value": f[6], "domain": f[0], "path": f[2] or "/", "secure": f[3].upper() == "TRUE",
                    "httpOnly": http_only, "expires": exp if exp > 0 else -1})
    return out


def import_cookies(ctx, site: str) -> int:
    """Nạp cookies-<site>.txt. Tệp mới: thay phiên cũ. Tệp đã nạp: chỉ bù cookie thiếu, giữ cookie trang đã tự làm mới."""
    mt = cookie_mtime(site)
    seen = (read_state().get("cookie_files") or {}).get(site) or {}
    if not mt or (seen.get("mtime") == mt and seen.get("manual")):  # --login sau khi xuất tệp: phiên tay mới hơn
        return 0
    ck = read_cookies(site)
    if not ck:
        log(f"  {cookie_file(site).name}: không có cookie dùng được (hết hạn hoặc sai định dạng).")
        mark_cookies(site, mt)
        return 0
    if seen.get("mtime") == mt:
        have = {(c["name"], c["domain"].lstrip(".")) for c in ctx.cookies()}
        ck = [c for c in ck if (c["name"], c["domain"].lstrip(".")) not in have]
    else:
        ctx.clear_cookies()
    good = 0
    for c in ck:
        try:
            ctx.add_cookies([c])
            good += 1
        except Exception:
            log(f"  {cookie_file(site).name}: bỏ qua cookie {c['name']} (trình duyệt không nhận).")
    mark_cookies(site, mt)
    if good:
        log(f"  {SITE_NAME[site]}: đã nạp {good} cookie từ {cookie_file(site).name}")
    return good


def mark_cookies(site: str, mtime: float, manual: bool = False):
    st = read_state()
    st.setdefault("cookie_files", {})[site] = {"mtime": mtime, "manual": manual}
    write_state(st)


def fresh_cookies(site: str) -> bool:
    """Tệp cookie chưa nạp lần nào, nên trạng thái khóa cũ không còn đúng: được thử lại đúng một lần."""
    mt = cookie_mtime(site)
    return bool(mt) and ((read_state().get("cookie_files") or {}).get(site) or {}).get("mtime") != mt


def platform_states() -> dict:
    """{site: {state: ok|needs_login|captcha_blocked|unknown, message, checked_at, login}}"""
    cur = dict(read_state().get("platforms", {}))
    for s in SITES:
        if fresh_cookies(s):
            cur[s] = {"state": "unknown", "checked_at": None, "message": f"Đã có {cookie_file(s).name}, lượt tìm sau sẽ dùng."
                      if read_cookies(s) else f"{cookie_file(s).name} không có cookie dùng được. Xuất lại."}
    return {s: {"state": "unknown", "message": "", "checked_at": None} | cur.get(s, {})
            | {"login": f"python -X utf8 {Path(__file__).with_name('img-search.py')} --login {s}"} for s in SITES}


def block(site: str, status: str) -> Blocked:
    n = SITE_NAME[site]
    why = f"{n} đòi xác minh CAPTCHA." if status == "captcha_blocked" else f"{n} cần đăng nhập."
    msg = f"{why} Chạy: img-search.py --login {site} rồi tự xử lý trong cửa sổ Chrome."
    if cookie_mtime(site):
        msg = f"{why} Cookie trong {cookie_file(site).name} chưa đủ để vào. Tự xử lý trong trình duyệt thường rồi xuất lại tệp, hoặc chạy: img-search.py --login {site}."
    set_platform(site, status, msg)
    return Blocked(status, msg, site)


def skip_reason(site: str) -> Blocked | None:
    """Chế độ auto không mở lại trang đang khóa. Chưa đăng nhập: chờ --login. CAPTCHA: thử lại sau 6 giờ."""
    p = read_state().get("platforms", {}).get(site) or {}
    if fresh_cookies(site):
        return None
    if p.get("state") == "needs_login":
        return Blocked("needs_login", p.get("message") or f"{SITE_NAME[site]} cần đăng nhập.", site)
    if p.get("state") == "captcha_blocked" and p.get("checked_at"):
        if datetime.now() - datetime.fromisoformat(p["checked_at"]) < timedelta(hours=CAPTCHA_COOLDOWN_H):
            return Blocked("captcha_blocked", p.get("message") or f"{SITE_NAME[site]} đang chặn.", site)
    return None


# ------------------------------------------------------------ nhận diện trang chặn

def is_captcha(url: str, text: str, title: str = "") -> bool:
    t = text[:4000].lower()
    return ("/sorry/" in url or "showcaptcha" in url or "captcha" in url.lower() or "punish" in url
            or "验证码" in title or "captcha" in title.lower() or "not a robot" in title.lower()
            or "unusual traffic" in t or "lưu lượng truy cập bất thường" in t or "异常流量" in t
            or "滑动验证" in t or "拖动下方滑块" in t or "are you a robot" in t or "are you not a robot" in t or "я не робот" in t)


def page_blocked(pg) -> bool:
    try:
        if is_captcha(pg.url, pg.inner_text("body"), pg.title()):
            return True
        # Khung xác minh nhúng (Alibaba "punish", ByteDance "verifycenter") chỉ tính khi đang hiện.
        for f in pg.frames[1:]:
            if re.search(r"verifycenter/captcha|/punish|nocaptcha", f.url):
                el = f.frame_element()
                box = el.bounding_box()
                if box and box["width"] > 150 and box["height"] > 100:
                    return True
    except Exception:
        pass
    return False


def logged_in(site: str, ctx, pg) -> bool | None:
    """True/False nếu biết chắc, None nếu nguồn không có dấu hiệu rõ."""
    if site in LOGIN_COOKIES:
        return any(c["name"] in LOGIN_COOKIES[site] and c["value"] for c in ctx.cookies())
    if site == "rednote":
        try:
            return bool(pg.evaluate("""() => { const u = window.__INITIAL_STATE__?.user; if (!u) return false;
                const v = u.loggedIn; return !!(v && typeof v === 'object' ? (v.value ?? v._value ?? v._rawValue) : v); }"""))
        except Exception:
            return None
    return None


def settle(pg, seconds: float):
    try:
        pg.wait_for_load_state("networkidle", timeout=int(seconds * 1000))
    except Exception:
        pass


def open_page(br, site: str):
    try:
        return br.page(profile=site)
    except Exception as e:
        if "already" in str(e).lower() or "closed" in str(e).lower() or "in use" in str(e).lower():
            raise RuntimeError(f"Hồ sơ Chrome {SITE_NAME[site]} đang mở (có thể cửa sổ --login chưa đóng). Đóng rồi tìm lại.") from e
        raise


# Gom thẻ kết quả theo link đích, kèm ảnh. Không bám class CSS vì các sàn đổi tên class liên tục.
CARDS_JS = """(rx) => {
  const re = new RegExp(rx), seen = new Map();
  for (const a of document.querySelectorAll('a[href]')) {
    if (!re.test(a.href)) continue;
    let box = a;
    for (let i = 0; i < 4 && box.parentElement && !(box.querySelector('img') && (box.innerText || '').trim().length > 5); i++) box = box.parentElement;
    const img = [...box.querySelectorAll('img')].find(i => (i.naturalWidth || i.width) >= 80) || box.querySelector('img');
    const text = (box.innerText || '').trim();
    const row = {url: a.href, title: (a.title || a.getAttribute('aria-label') || (img && img.alt) || text.split('\\n').find(s => s.trim().length > 5) || '').trim().slice(0, 200),
                 snippet: text.slice(0, 300), thumb: img ? (img.currentSrc || img.src || img.dataset.src || '') : ''};
    const old = seen.get(a.href);
    if (!old || (!old.thumb && row.thumb) || (!old.title && row.title)) seen.set(a.href, row);
  }
  return [...seen.values()].slice(0, 60);
}"""


def wait_cards(pg, rx: str, seconds: int = 18, least: int = 4) -> list[dict]:
    rows: list[dict] = []
    for _ in range(seconds):
        time.sleep(1)
        if page_blocked(pg):
            return rows
        try:
            rows = pg.evaluate(CARDS_JS, rx)
        except Exception:
            continue
        if len(rows) >= least:
            time.sleep(1.5)
            try:
                return pg.evaluate(CARDS_JS, rx)
            except Exception:
                return rows
    return rows


# ------------------------------------------------------------ từng nguồn

def engine_lens(br, public_url: str) -> list[dict]:
    pg = open_page(br, "lens")
    pg.goto("https://lens.google.com/uploadbyurl?hl=vi&url=" + urllib.parse.quote(public_url, safe=""),
            wait_until="domcontentloaded", timeout=45000)
    settle(pg, 10)
    time.sleep(2)
    if page_blocked(pg):
        raise block("lens", "captcha_blocked")
    if "accounts.google.com" in pg.url:
        raise block("lens", "needs_login")
    rows = [r for r in wait_cards(pg, r"^https?://(?!([a-z0-9-]+\.)*(google|gstatic|youtube-nocookie)\.)", 8) if r["title"]]
    set_platform("lens", "ok")
    return [r | {"source": "lens"} for r in rows]


TAOBAO_ITEM = r"(item\.taobao\.com/item\.htm|detail\.tmall\.com/item\.htm|(item|detail)\.[a-z.]*(taobao|tmall)\.com/.*id=\d+)"


def short_item_url(url: str) -> str:
    """Link Taobao/Tmall gọn: giữ mỗi id sản phẩm."""
    u = urllib.parse.urlsplit(url)
    i = urllib.parse.parse_qs(u.query).get("id", [""])[0]
    return f"https://{u.netloc}{u.path}?id={i}" if i else url


def engine_taobao(br, image: str, keyword: str = "") -> list[dict]:
    """Tìm bằng ảnh (搜同款): nạp tệp ảnh đã tách nền vào ô chọn ảnh của trang tìm Taobao."""
    pg = open_page(br, "taobao")
    pg.goto("https://s.taobao.com/search?q=" + urllib.parse.quote(keyword or "真皮女包"), wait_until="domcontentloaded", timeout=45000)
    settle(pg, 6)
    if "login.taobao.com" in pg.url or not logged_in("taobao", pg.context, pg):
        raise block("taobao", "needs_login")
    if page_blocked(pg):
        raise block("taobao", "captcha_blocked")
    box = pg.locator("#image-search-custom-file-input, input[type=file]").first
    before = pg.url
    box.set_input_files(image, timeout=10000)
    time.sleep(2)
    for label in ("#image-search-upload-button", "text=/^搜索图片$/"):
        try:
            b = pg.locator(label).first
            if b.is_visible():
                b.click(timeout=2000)
                break
        except Exception:
            pass
    for _ in range(15):
        if pg.url != before:
            break
        time.sleep(1)
    if page_blocked(pg):
        raise block("taobao", "captcha_blocked")
    if pg.url == before:
        raise RuntimeError("Taobao không nhận ảnh tải lên (giao diện có thể đã đổi).")
    rows = wait_cards(pg, TAOBAO_ITEM)
    if not rows and page_blocked(pg):
        raise block("taobao", "captcha_blocked")
    set_platform("taobao", "ok")
    return [r | {"url": short_item_url(r["url"]), "source": "taobao"} for r in rows if r["title"]]


def item_video(br, site: str, url: str) -> str:
    """Link mp4 video giới thiệu trên trang sản phẩm Taobao/Tmall/1688, rỗng nếu không có."""
    pg = open_page(br, site)
    found: list[str] = []
    grab = lambda r: found.append(r.url) if re.search(r"\.mp4(\?|$)", r.url) and allowed_video_host(r.url) else None  # noqa: E731
    pg.goto("about:blank")  # dứt hẳn trang trước, kẻo video của nó về muộn bị gán cho sản phẩm này
    pg.wait_for_timeout(300)
    pg.on("response", grab)
    try:
        pg.goto(url, wait_until="domcontentloaded", timeout=30000)
        src = ""
        for _ in range(6):
            pg.wait_for_timeout(1000)
            src = pg.evaluate("() => document.querySelector('video')?.currentSrc || document.querySelector('video')?.src || ''")
            if src or found:
                break
        if not (src or found) and page_blocked(pg):
            raise block(site, "captcha_blocked")
        return next((u for u in [src, *found] if u.startswith("http") and allowed_video_host(u)), "")
    finally:
        pg.remove_listener("response", grab)


def allowed_video_host(url: str) -> bool:
    u = urllib.parse.urlsplit(url)
    return u.scheme == "https" and bool(re.search(r"(^|\.)(taobao\.com|tmall\.com|alicdn\.com|tbcdn\.cn|1688\.com)$", (u.hostname or "").lower()))


def parse_1688_offers(body: str) -> list[dict]:
    """Bóc sản phẩm từ dữ liệu tìm bằng ảnh của 1688 (JSON, có thể bọc trong hàm callback)."""
    try:
        j = json.loads(body[body.index("{"):body.rindex("}") + 1])
        items = j["data"]["data"]["OFFER"]["items"]
    except (ValueError, KeyError, TypeError):
        return []
    out = []
    for it in items or []:
        d = (it or {}).get("data") or {}
        if not d.get("offerId") or not d.get("title"):
            continue
        price = (d.get("priceInfo") or {}).get("price") or ""
        pic = d.get("offerPicUrl") or (d.get("offerPic") or {}).get("pic") or ""
        out.append({"url": f"https://detail.1688.com/offer/{d['offerId']}.html", "title": re.sub(r"<[^>]+>", "", d["title"])[:200],
                    "snippet": f"¥{price}" if price else "", "thumb": pic, "source": "1688"})
    return out


def engine_1688(br, image: str) -> list[dict]:
    """Tìm bằng ảnh: nạp tệp ảnh đã tách nền vào ô chọn ảnh rồi bấm nút tìm của trang."""
    pg = open_page(br, "1688")
    got: list[dict] = []
    answered = []

    def on_resp(r):
        if "mtop.relationrecommend" in r.url:
            try:
                body = r.text()
            except Exception:
                return
            if '"OFFER"' in body:
                answered.append(1)
                got.extend(parse_1688_offers(body))
    pg.on("response", on_resp)
    try:
        pg.goto("https://s.1688.com/youyuan/index.htm?tab=imageSearch", wait_until="domcontentloaded", timeout=45000)
        settle(pg, 6)
        if page_blocked(pg):
            raise block("1688", "captcha_blocked")
        if re.search(r"login\.(1688|taobao)\.com", pg.url) or not logged_in("1688", pg.context, pg):
            raise block("1688", "needs_login")
        pg.locator("input[type=file]").first.set_input_files(image, timeout=10000)
        btn = pg.get_by_text(re.compile(r"^\s*(搜索图片|Tìm kiếm hình ảnh|Search images?)\s*$", re.I)).first
        btn.wait_for(state="visible", timeout=12000)
        btn.click(timeout=5000)
        for _ in range(25):
            pg.wait_for_timeout(1000)
            if got or page_blocked(pg):
                break
        if not got and page_blocked(pg):
            raise block("1688", "captcha_blocked")
        if not got and not answered:
            raise RuntimeError("1688 không trả kết quả cho ảnh (giao diện có thể đã đổi).")
    finally:
        pg.remove_listener("response", on_resp)
    set_platform("1688", "ok")
    return list({r["url"]: r for r in got}.values())


def parse_rednote_items(j: dict) -> list[dict]:
    """Bóc kết quả tìm của RedNote từ JSON trang tự tải. Chỉ lấy bài video."""
    out = []
    for it in ((j or {}).get("data") or {}).get("items") or []:
        n = it.get("note_card") or {}
        if not it.get("id") or n.get("type") != "video":
            continue
        tok = it.get("xsec_token") or ""
        c = n.get("cover") or {}
        out.append({"url": f"https://www.rednote.com/explore/{it['id']}" + (f"?xsec_token={urllib.parse.quote(tok, safe='')}&xsec_source=pc_search" if tok else ""),
                    "title": n.get("display_title") or "Bài RedNote", "thumb": c.get("url_default") or c.get("url_pre") or c.get("url") or "",
                    "source": "rednote"})
    return out


def engine_rednote(br, keyword: str) -> list[dict]:
    """RedNote bản web không có tìm bằng ảnh: tìm video theo từ khóa chi tiết, sau đó chấm % bằng ảnh bìa."""
    pg = open_page(br, "rednote")
    got: list[dict] = []

    def on_resp(r):
        if "/web/v1/search/notes" in r.url:
            try:
                got.extend(parse_rednote_items(r.json()))
            except Exception:
                pass
    pg.on("response", on_resp)
    try:
        pg.goto("https://www.rednote.com/search_result?type=51&keyword=" + urllib.parse.quote(keyword), wait_until="domcontentloaded", timeout=45000)
        settle(pg, 6)
        if page_blocked(pg):
            raise block("rednote", "captcha_blocked")
        if not got and not logged_in("rednote", pg.context, pg):
            raise block("rednote", "needs_login")
        for _ in range(10):
            if got:
                break
            time.sleep(1)
        for _ in range(2):
            pg.mouse.wheel(0, 2500)
            time.sleep(1.5)
    finally:
        pg.remove_listener("response", on_resp)
    set_platform("rednote", "ok")
    return got


def parse_douyin_items(j: dict) -> list[dict]:
    """Bóc video từ JSON tìm kiếm Douyin (search/item hoặc general/search)."""
    out = []
    for it in (j or {}).get("data") or (j or {}).get("aweme_list") or []:
        a = it.get("aweme_info") or (it if it.get("aweme_id") else None)
        v = (a or {}).get("video") or {}
        if not a or not v:
            continue
        cov = [u for k in ("cover", "origin_cover", "dynamic_cover") for u in ((v.get(k) or {}).get("url_list") or [])[:1]]
        out.append({"url": f"https://www.douyin.com/video/{a['aweme_id']}", "title": (a.get("desc") or "Video Douyin")[:200],
                    "thumb": cov[0] if cov else "", "thumbs": cov[1:], "duration": round((v.get("duration") or 0) / 1000), "source": "douyin"})
    return out


def engine_douyin(br, keyword: str) -> list[dict]:
    pg = open_page(br, "douyin")
    got: list[dict] = []

    def on_resp(r):
        if re.search(r"/aweme/v1/web/(search/item|general/search)", r.url):
            try:
                got.extend(parse_douyin_items(r.json()))
            except Exception:
                pass
    pg.on("response", on_resp)
    try:
        pg.goto("https://www.douyin.com/search/" + urllib.parse.quote(keyword) + "?type=video", wait_until="domcontentloaded", timeout=45000)
        for _ in range(14):
            time.sleep(1)
            if got:
                break
            if page_blocked(pg):
                raise block("douyin", "captcha_blocked")
        if got:
            pg.mouse.wheel(0, 2500)
            time.sleep(2)
        elif not logged_in("douyin", pg.context, pg):
            raise block("douyin", "needs_login")
    finally:
        pg.remove_listener("response", on_resp)
    set_platform("douyin", "ok")
    return got


# ------------------------------------------------------------ đăng nhập thủ công

def manual_login(br, site: str, minutes: int) -> dict:
    """Mở Chrome hồ sơ riêng cho người dùng TỰ đăng nhập hoặc tự xác minh. Tool chỉ chờ và ghi trạng thái."""
    ctx = br.profile(site, visible=True)
    pg = ctx.pages[0] if ctx.pages else ctx.new_page()
    pg.goto(LOGIN_URLS[site], wait_until="domcontentloaded")
    log(f"Đã mở Chrome ({SITE_NAME[site]}). Tự đăng nhập hoặc xác minh, xong thì ĐÓNG cửa sổ. Chờ tối đa {minutes} phút.")
    good, blocked, told = None, False, False
    deadline = time.time() + minutes * 60
    while time.time() < deadline:
        try:
            if not ctx.pages:
                break
            cur = ctx.pages[-1]
            good, blocked = logged_in(site, ctx, cur), page_blocked(cur)
            if good and not blocked and not told:
                told = True
                log("Đã nhận phiên đăng nhập. Đóng cửa sổ Chrome để lưu.")
            time.sleep(2)
        except Exception:
            break
    if blocked:
        state = "captcha_blocked"
    elif good is False:
        # Douyin cho khách tìm sau khi xác minh, nên không có cookie đăng nhập vẫn đáng thử lại.
        state = "unknown" if site == "douyin" else "needs_login"
    else:
        state = "ok"
    n = SITE_NAME[site]
    msg = {"ok": f"Đã lưu phiên {n}.", "unknown": f"Đã đóng {n}. Lượt tìm sau sẽ thử lại.",
           "needs_login": f"{n} vẫn chưa đăng nhập. Chạy lại --login {site}.",
           "captcha_blocked": f"{n} vẫn còn trang xác minh. Chạy lại --login {site}."}[state]
    set_platform(site, state, "" if state == "ok" else msg)
    if state == "ok" and cookie_mtime(site):
        mark_cookies(site, cookie_mtime(site), manual=True)
    return {"ok": state in ("ok", "unknown"), "status": state if state != "unknown" else "ok", "message": msg}
