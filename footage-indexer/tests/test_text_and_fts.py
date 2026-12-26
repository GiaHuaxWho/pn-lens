from conftest import add_shot, add_video

from footage_indexer.search import SearchFilters, search
from footage_indexer.text_utils import (as_list, build_search_text, fts_match_expression, normalize_vi,
                                        strip_diacritics)


def test_strip_diacritics_vietnamese():
    assert strip_diacritics("Đục gỗ cận tay") == "Duc go can tay"
    assert strip_diacritics("Cà phê sữa đá") == "Ca phe sua da"
    assert strip_diacritics("thợ thủ công mài dao") == "tho thu cong mai dao"
    assert strip_diacritics("") == ""


def test_normalize_vi_collapses_and_lowercases():
    assert normalize_vi("  ĐÁ   Cuội,  ÁNH sáng!! ") == "da cuoi anh sang"
    assert normalize_vi("Nguyễn ỷ ửng") == "nguyen y ung"


def test_build_search_text_combines_fields():
    s = build_search_text("Đục gỗ", "chisel wood", ["cận tay", "xưởng"], None)
    assert s == "duc go chisel wood can tay xuong"


def test_fts_expression_quotes_tokens_and_adds_stripped_variants():
    expr = fts_match_expression('đục "gỗ" AND -cận')
    assert '"đục"' in expr and '"duc"' in expr and '"gỗ"' in expr and '"go"' in expr
    assert '"and"' not in expr  # FTS reserved word dropped
    assert fts_match_expression("  !!  ") == ""


def test_as_list_variants():
    assert as_list('["a", "b"]') == ["a", "b"]
    assert as_list("a, b ,") == ["a", "b"]
    assert as_list(None) == []


def _library(conn):
    v = add_video(conn)
    s1 = add_shot(conn, v, 0, desc_vi="Cận cảnh tay thợ đục gỗ", desc_en="Close-up of hands chiseling wood",
                  action="chiseling", subject="hands", tags_vi=["đục gỗ", "cận tay"], tags_en=["chisel", "wood"])
    s2 = add_shot(conn, v, 1, desc_vi="Ly cà phê sữa đá trên bàn", desc_en="Iced milk coffee on a table",
                  action="still life", subject="coffee", tags_vi=["cà phê"], tags_en=["coffee"], start=4)
    s3 = add_shot(conn, v, 2, desc_vi="Đá mài tạo tia lửa", desc_en="Grinding stone throwing sparks",
                  action="grinding", subject="metal", tags_vi=["tia lửa", "mài"], tags_en=["sparks"], start=8)
    return s1, s2, s3


def test_fts_matches_with_and_without_diacritics(conn):
    s1, s2, s3 = _library(conn)
    for q in ("đục gỗ", "duc go", "DỤC GỖ", "chisel"):
        res = search(conn, q, SearchFilters(), mode="fts")
        assert res["results"][0]["shot_id"] == s1, q
    res = search(conn, "ca phe", SearchFilters(), mode="fts")
    assert [r["shot_id"] for r in res["results"]] == [s2]


def test_fts_dj_letter_matches_unaccented_d(conn):
    _, _, s3 = _library(conn)
    # 'đá' must be found when the agent types 'da' (đ is not a combining mark; handled by search_text_norm)
    res = search(conn, "da mai tia lua", SearchFilters(), mode="fts")
    assert res["results"][0]["shot_id"] == s3


def test_fts_index_follows_updates_and_deletes(conn):
    s1, _, _ = _library(conn)
    conn.execute("UPDATE shots SET description_vi='Cưa gỗ thông', search_text_norm='cua go thong', "
                 "tags_vi='[]', description_en='sawing pine', tags_en='[]', action='sawing' WHERE id=?", (s1,))
    conn.commit()
    assert search(conn, "chisel", SearchFilters(), mode="fts")["count"] == 0
    assert search(conn, "cua go", SearchFilters(), mode="fts")["results"][0]["shot_id"] == s1
    conn.execute("DELETE FROM shots WHERE id=?", (s1,))
    conn.commit()
    assert search(conn, "cua go", SearchFilters(), mode="fts")["count"] == 0
