import html as html_mod
import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date

from PyQt6.QtCore import QThread, pyqtSignal


PLAYER_CLASS_IDS = [
    "1_white",
    "2_black",
    "3_red",
    "4_blue",
    "5_yellow",
    "6_green",
    "7_pink",
]

# Official KCYCLE decision race card page (contains all daily races + training grounds)
KCYCLE_DECISION_URL = "https://www.kcycle.or.kr/race/card/decision"

# Default endpoint for KSPO (국민체육진흥공단) 경륜-출주표 Open API on data.go.kr
DEFAULT_KSPO_ENDPOINT = os.environ.get(
    "KSPO_API_URL",
    "https://apis.data.go.kr/B551014/SRVC_OD_API_CRA_RACE_PLAN/todz_api_cra_race_plan_i",
)


def is_solo_training_ground(team_name: str) -> bool:
    """Return True if a training ground represents an unaffiliated/individual rider."""
    cleaned = (team_name or "").strip()
    if not cleaned:
        return True
    upper = cleaned.upper()
    if upper in ("IND", "NONE", "-", "N/A"):
        return True
    # e.g. '개인', '서울개인', '경기개인' must never be grouped together
    if "개인" in cleaned:
        return True
    return False


def summarize_shared_training_grounds(players_dict: dict) -> list:
    """
    Return list of (training_ground, [back_no_str, ...]) for training grounds
    shared by 2 or more riders in the same race (excluding solo/'개인').
    """
    groups = {}
    for p_id in PLAYER_CLASS_IDS:
        info = players_dict.get(p_id)
        if not isinstance(info, dict):
            continue
        tg = (info.get("team_name") or "").strip()
        if is_solo_training_ground(tg):
            continue
        back_no = p_id.split("_")[0]
        groups.setdefault(tg, []).append(back_no)
    return [(tg, nums) for tg, nums in groups.items() if len(nums) >= 2]


def normalize_players_dict(raw_players: dict) -> dict:
    """Ensure every player entry has clean text1, text2, and team_name keys."""
    cleaned = {}
    for p_id in PLAYER_CLASS_IDS:
        if p_id in raw_players and isinstance(raw_players[p_id], dict):
            info = raw_players[p_id]
            cleaned[p_id] = {
                "text1": str(info.get("text1", "")).strip(),
                "text2": str(info.get("text2", "")).strip(),
                "team_name": str(info.get("team_name", "개인")).strip() or "개인",
            }
    return cleaned


class RaceLineupManager:
    """Manages multi-race JSON lineups and live race switching (Ctrl+R)."""

    def __init__(self, races=None):
        self.races = []
        self.current_index = 0
        if races:
            self.set_races(races)

    def set_races(self, races: list):
        valid = []
        for idx, r in enumerate(races):
            if isinstance(r, dict) and isinstance(r.get("players"), dict):
                valid.append({
                    "race_no": int(r.get("race_no", idx + 1)),
                    "title": str(r.get("title", f"{idx + 1}경주")),
                    "players": normalize_players_dict(r["players"]),
                })
        self.races = valid
        self.current_index = 0

    def has_races(self) -> bool:
        return len(self.races) > 0

    def current_race(self):
        if not self.races:
            return None
        return self.races[self.current_index]

    def next_race(self):
        if not self.races:
            return None
        self.current_index = (self.current_index + 1) % len(self.races)
        return self.races[self.current_index]

    def prev_race(self):
        if not self.races:
            return None
        self.current_index = (self.current_index - 1) % len(self.races)
        return self.races[self.current_index]

    def update_current_players(self, players_dict: dict):
        cleaned = normalize_players_dict(players_dict)
        if not self.races:
            self.races = [{"race_no": 1, "title": "1경주", "players": cleaned}]
            self.current_index = 0
        else:
            self.races[self.current_index]["players"] = cleaned

    def load_from_json(self, file_path: str):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict) and isinstance(data.get("races"), list):
            self.set_races(data["races"])
        elif isinstance(data, list):
            self.set_races(data)
        elif isinstance(data, dict) and isinstance(data.get("players"), dict):
            self.set_races([data])
        elif isinstance(data, dict):
            # Direct mapping {"1_white": {...}, ...}
            self.set_races([{"race_no": 1, "title": "1경주", "players": data}])
        else:
            raise ValueError("지원하지 않는 JSON 형식입니다.")

        if not self.races:
            raise ValueError("JSON 파일에 유효한 경주 선수 정보가 없습니다.")
        return self.current_race()

    def save_to_json(self, file_path: str):
        payload = {"races": self.races}
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


def _extract_first(item: dict, keys, default=""):
    for k in keys:
        if k in item and item[k] not in (None, ""):
            return str(item[k]).strip()
    return default


def _parse_kspo_items(items: list, target_race_no: int) -> dict:
    """Convert KSPO Open API items into KeirinTracker players dict."""
    players = {}
    for item in items:
        if not isinstance(item, dict):
            continue

        # Filter by race number if present in payload
        r_no_str = _extract_first(item, ["race_no", "RACE_NO", "raceNo"])
        if r_no_str and r_no_str.isdigit() and int(r_no_str) != int(target_race_no):
            continue

        back_no_str = _extract_first(item, ["back_no", "BACK_NO", "chul_no", "CHUL_NO", "lane_no", "racer_no"])
        if not back_no_str or not back_no_str.isdigit():
            continue
        back_no = int(back_no_str)
        if not (1 <= back_no <= 7):
            continue

        class_id = PLAYER_CLASS_IDS[back_no - 1]
        name = _extract_first(item, ["racer_nm", "RACER_NM", "nm", "name"], f"선수{back_no}")
        team = _extract_first(item, ["area_nm", "AREA_NM", "team_nm", "TEAM_NM", "trng_plc_nm"], "개인")

        grade = _extract_first(item, ["racer_grd_cd", "grade", "GRADE"])
        tactic = _extract_first(item, ["tactic", "TACTIC", "main_tactic"])
        win_rt = _extract_first(item, ["win_rt", "WIN_RT", "win_rate"])
        quin_rt = _extract_first(item, ["quin_rt", "QUIN_RT", "high_rate"])

        meta_parts = []
        if grade:
            meta_parts.append(grade)
        if tactic:
            meta_parts.append(tactic)
        if win_rt:
            meta_parts.append(f"승{win_rt}%")
        elif quin_rt:
            meta_parts.append(f"연{quin_rt}%")

        players[class_id] = {
            "text1": name[:6],
            "text2": " · ".join(meta_parts),
            "team_name": team or "개인",
        }

    return players


def fetch_kspo_keirin_lineup(
    service_key: str,
    race_date: str = None,
    race_no: int = 1,
    endpoint: str = None,
    timeout: float = 8.0,
) -> dict:
    """
    Fetch Keirin race lineup from data.go.kr (국민체육진흥공단 경륜-출주표 API).
    Supports both JSON and XML responses safely using only Python stdlib.
    """
    key = (service_key or os.environ.get("KSPO_API_KEY", "")).strip()
    if not key:
        raise ValueError("공공데이터포털 인증키(Service Key)를 입력하거나 KSPO_API_KEY 환경변수를 설정하세요.")

    r_date = (race_date or date.today().strftime("%Y%m%d")).replace("-", "").strip()
    url_base = (endpoint or DEFAULT_KSPO_ENDPOINT).strip()

    # Handle both already URL-encoded and raw decoded service keys
    encoded_key = key if "%" in key else urllib.parse.quote(key, safe="")
    query = (
        f"serviceKey={encoded_key}"
        f"&pageNo=1&numOfRows=50&resultType=json"
        f"&stnd_yr={r_date[:4]}&race_ymd={r_date}&race_no={int(race_no)}"
    )
    full_url = f"{url_base}?{query}"

    req = urllib.request.Request(full_url, headers={"User-Agent": "KeirinTracker/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_bytes = resp.read()
        body_text = raw_bytes.decode("utf-8", errors="replace").strip()

    items = []
    if body_text.startswith("{"):
        data = json.loads(body_text)
        # Standard data.go.kr JSON envelope: response -> body -> items -> item
        node = data.get("response", data)
        body = node.get("body", node) if isinstance(node, dict) else {}
        items_node = body.get("items", {}) if isinstance(body, dict) else {}
        if isinstance(items_node, dict):
            raw_items = items_node.get("item", [])
        elif isinstance(items_node, list):
            raw_items = items_node
        else:
            raw_items = []
        items = raw_items if isinstance(raw_items, list) else ([raw_items] if raw_items else [])
    elif body_text.startswith("<"):
        root = ET.fromstring(body_text)
        for item_el in root.findall(".//item"):
            items.append({child.tag: (child.text or "").strip() for child in item_el})
    else:
        raise ValueError("API 응답 형식을 해석할 수 없습니다.")

    players = _parse_kspo_items(items, race_no)
    if not players:
        raise ValueError(f"{r_date} {race_no}경주 출주표 데이터가 비어 있습니다. (일자/경주번호/인증키 확인)")

    return {
        "race_no": int(race_no),
        "title": f"{r_date} {race_no}경주",
        "players": players,
    }


class ApiFetchWorker(QThread):
    """Non-blocking background worker for KSPO Open API calls."""
    fetched = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, service_key: str, race_date: str, race_no: int):
        super().__init__()
        self.service_key = service_key
        self.race_date = race_date
        self.race_no = race_no

    def run(self):
        try:
            race = fetch_kspo_keirin_lineup(self.service_key, self.race_date, self.race_no)
            self.fetched.emit(race)
        except Exception as e:
            self.failed.emit(str(e))


def _strip_html(raw: str) -> str:
    text = re.sub(r"<br\s*/?>", " ", raw, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html_mod.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _first_int(text: str) -> int:
    m = re.search(r"\d+", text or "")
    return int(m.group(0)) if m else 0


def parse_kcycle_decision_html(html_text: str) -> list:
    """
    Parse all daily races from https://www.kcycle.or.kr/race/card/decision HTML.
    Returns a list of RaceLineupManager-compatible race dicts with player names,
    training grounds (team_name), grade, main tactic, and cohort.
    """
    races = []
    # Split by race sections: <div class="cptLinkSection" id="r...">
    sections = re.split(r'<div\s+class="cptLinkSection"[^>]*>', html_text)
    tactic_labels = ["선행", "젖히기", "추입", "마크"]

    for sec in sections[1:]:
        h2_m = re.search(r"<h2[^>]*>(.*?)</h2>", sec, flags=re.S | re.I)
        if not h2_m:
            continue
        title = _strip_html(h2_m.group(1))
        if "경주" not in title:
            continue

        race_no_m = re.search(r"(\d+)\s*경주", title)
        race_no = int(race_no_m.group(1)) if race_no_m else (len(races) + 1)

        # First excel_table inside the section is the main rider info table
        tbl_m = re.search(r'<table[^>]*class="[^"]*excel_table[^"]*"[^>]*>(.*?)</table>', sec, flags=re.S | re.I)
        if not tbl_m:
            continue
        tbody_m = re.search(r"<tbody[^>]*>(.*?)</tbody>", tbl_m.group(1), flags=re.S | re.I)
        if not tbody_m:
            continue

        players = {}
        for tr_m in re.finditer(r"<tr[^>]*>(.*?)</tr>", tbody_m.group(1), flags=re.S | re.I):
            row_html = tr_m.group(1)
            num_m = re.search(r'<span[^>]*class="[^"]*sign[^"]*"[^>]*>\s*(\d)\s*</span>', row_html, flags=re.S | re.I)
            name_m = re.search(r'<a[^>]*class="[^"]*player[^"]*"[^>]*>(.*?)</a>', row_html, flags=re.S | re.I)
            if not num_m or not name_m:
                continue

            back_no = int(num_m.group(1))
            if not (1 <= back_no <= 7):
                continue

            name = _strip_html(name_m.group(1))
            other_m = re.search(r'<div[^>]*class="other"[^>]*>(.*?)</div>', row_html, flags=re.S | re.I)
            cohort = ""
            if other_m:
                other_txt = _strip_html(other_m.group(1))
                c_m = re.search(r"(\d+기)", other_txt)
                cohort = c_m.group(1) if c_m else other_txt.split("/")[0].strip()

            tds = [_strip_html(m.group(1)) for m in re.finditer(r"<td[^>]*>(.*?)</td>", row_html, flags=re.S | re.I)]
            # td indices: 0=기어배수, 1=200m기록, 2=훈련지, 3=승률, 4=연대율, 5=삼연대율,
            #             6=입상/출전, 7=선행, 8=젖히기, 9=추입, 10=마크, 11=등급조정, 12=평균득점
            training_ground = tds[2] if len(tds) > 2 and tds[2] else "개인"

            # Infer primary tactic from highest tactic count
            main_tactic = ""
            if len(tds) > 10:
                counts = [_first_int(tds[7 + i]) for i in range(4)]
                max_c = max(counts)
                if max_c > 0:
                    main_tactic = tactic_labels[counts.index(max_c)]

            # Current grade e.g. "(현재) A3 (이전) B1" -> "A3"
            grade = ""
            if len(tds) > 11:
                g_m = re.search(r"\(현재\)\s*([A-Z]\d|특선|우수|선발)", tds[11])
                if g_m:
                    grade = g_m.group(1)

            meta_parts = [p for p in (grade, main_tactic, cohort) if p]
            class_id = PLAYER_CLASS_IDS[back_no - 1]
            players[class_id] = {
                "text1": name[:6],
                "text2": " · ".join(meta_parts),
                "team_name": training_ground,
            }

        if players:
            races.append({
                "race_no": race_no,
                "title": title,
                "players": normalize_players_dict(players),
            })

    return races


def fetch_kcycle_decision_races(url: str = KCYCLE_DECISION_URL, timeout: float = 12.0) -> list:
    """Fetch and parse all daily races from kcycle.or.kr/race/card/decision."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "ko-KR,ko;q=0.9",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        html_text = resp.read().decode("utf-8", errors="replace")

    races = parse_kcycle_decision_html(html_text)
    if not races:
        raise ValueError("kcycle.or.kr 확정출주표에서 경주 데이터를 찾지 못했습니다. (휴장일이거나 출주표 미확정 상태일 수 있습니다)")
    return races


def parse_kcycle_pasted_text(raw_text: str) -> list:
    """
    Parse copy-pasted race card text from kcycle.or.kr/race/card/decision.
    Extracts race title, 1-7 rider names, cohort, training ground, and grade.
    """
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("붙여넣은 출주표 텍스트가 비어 있습니다.")

    # Detect race title (e.g. "창원 01경주 (우수 11:00)")
    title_m = re.search(r"([가-힣]+\s*\d+\s*경주[^\n]*)", text)
    title = title_m.group(1).strip() if title_m else "1경주"
    rno_m = re.search(r"(\d+)\s*경주", title)
    race_no = int(rno_m.group(1)) if rno_m else 1

    # Limit parsing to main rider info section if "출전선수 상담" appears below
    main_section = re.split(r"출전선수\s*상담|최근성적", text)[0]

    # Match each rider block: back_no, Korean name, cohort/age, gear, 200m record, training ground
    pattern = re.compile(
        r"(?:^|\n)\s*([1-7])\s*\n\s*([가-힣]{2,5})\s*\n\s*(\d+기/\d+세)\s+"
        r"\d+\.\d+\s+\d+[\"″'’]\d+\s+([가-힣A-Za-z0-9]+)",
        re.MULTILINE,
    )
    players = {}
    matches = list(pattern.finditer(main_section))
    for idx, m in enumerate(matches):
        back_no = int(m.group(1))
        name = m.group(2).strip()
        cohort = m.group(3).split("/")[0].strip()
        training_ground = m.group(4).strip()

        # Look for current grade in this rider's slice until next match
        slice_start = m.end()
        slice_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(main_section)
        rider_slice = main_section[slice_start:slice_end]
        g_m = re.search(r"\(현재\)\s*([A-Z]\d|특선|우수|선발)", rider_slice)
        grade = g_m.group(1) if g_m else ""

        meta_parts = [p for p in (grade, cohort) if p]
        class_id = PLAYER_CLASS_IDS[back_no - 1]
        players[class_id] = {
            "text1": name[:6],
            "text2": " · ".join(meta_parts),
            "team_name": training_ground or "개인",
        }

    if not players:
        raise ValueError("출주표 텍스트에서 선수/훈련지 정보를 인식하지 못했습니다. kcycle.or.kr 확정출주표 표 영역을 그대로 복사해 붙여넣어 주세요.")

    return [{
        "race_no": race_no,
        "title": title,
        "players": normalize_players_dict(players),
    }]


class KcycleFetchWorker(QThread):
    """Non-blocking background worker to fetch all daily races from kcycle.or.kr."""
    fetched = pyqtSignal(list)
    failed = pyqtSignal(str)

    def __init__(self, url: str = KCYCLE_DECISION_URL):
        super().__init__()
        self.url = url

    def run(self):
        try:
            races = fetch_kcycle_decision_races(self.url)
            self.fetched.emit(races)
        except Exception as e:
            self.failed.emit(str(e))
