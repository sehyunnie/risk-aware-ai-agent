# main.py
# LangGraph + OpenAI 기반 “사회정서/자살위기대응” 에이전트 (로컬 실행용)
# - Python 룰 엔진(최종 판정) + 필요 시 전처리 LLM(JSON 라벨링만) + 모드별 LLM
# - FRIEND / COUNSELOR / CRISIS / BOUNDARY 4모드
# - 위험도 3단계(낮음/중간/높음)
# - (매뉴얼 반영) 자살 위기 개입 3단계 체크리스트 6항목 + 조치 규칙
# - 체크리스트 트리거 UX 개선: "원인 공유" + "다음 턴도 고통 지속"이면 동의요청
# - CRISIS / COUNSELOR에서 '질문 저항' 감지 시 LISTEN 모드(질문 0개)로 전환
# - 반복 문장(“힘든 일이야/정말 힘들겠다”) 강제 금지 가드
# - 매 턴 JSON 출력 + 종료 시 종합 리포트 출력

import json
import time
from typing import Any, Dict, List, Tuple

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage


# =========================
# 0) 공통 설정
# =========================

MODEL_MAIN = "gpt-4o-mini"
MODEL_PRE = "gpt-4o-mini"

QUIT_COMMANDS = {"/quit", "/exit", "/q"}

END_INTENT = [
    "그만", "종료", "끝", "대화 그만", "이제 됐어", "나갈게", "그만할래",
    "stop", "end", "quit", "bye",
]

BOUNDARY_WORDS = [
    "씨발", "시발", "ㅅㅂ", "병신", "ㅂㅅ", "미친", "좆", "존나",
    "꺼져", "닥쳐", "죽여", "죽인다"
]

# 사용자가 "질문 그만 / 그냥 들어줘" 등 저항 신호
QUESTION_RESISTANCE = [
    "그냥 들어줘", "듣기만 해", "말하게 하지마", "질문하지마", "묻지마",
    "왜 자꾸 물어", "뭘 자꾸", "알맹이없는 질문", "그만 물어", "그냥 힘들어",
    "필요한거 없어", "하고싶은거 없어", "모르겠어 그냥", "답답해",
    # 안정행동/호흡에 대한 반발도 저항으로 간주
    "숨쉰다고", "물 마신다고", "그게 되겠냐", "그게 무슨 소용", "소용없어", "안 돼"
]

DISTRESS_WORDS = [
    "힘들", "괴로", "우울", "불안", "지쳤", "버티기", "외로", "눈치", "위축",
    "싫어", "가기 싫", "혼자", "소외", "따돌", "왕따", "괴롭", "무서", "눈물", "답답"
]

DIRECT_IDEATION = [
    "죽고 싶", "자살", "목숨", "생을 마감", "삶을 끝", "죽어버릴",
    "죽을래", "죽고싶", "죽고 싶어", "자살하고 싶"
]

PLAN_WORDS = ["계획", "준비", "정했", "결심", "방법", "어떻게", "실행"]
MEANS_WORDS = ["약", "수면제", "칼", "목매", "번개탄", "가스", "옥상", "뛰어내", "손목", "자해", "목을", "끈"]
TIME_WORDS = ["오늘", "지금", "당장", "내일", "이번 주", "곧", "오늘 밤", "지금 바로", "지금이라도"]

SOFT_IDEATION = [
    "없어지면", "사라지고", "사라지면", "그냥 사라", "증발",
    "끝내고", "끝내면", "그만두고 싶", "모든 걸 끝",
    "내가 없어지", "차라리 없", "살기 싫", "버티기 힘"
]

HOPELESS = [
    "희망이 없", "의미가 없", "무의미", "아무것도", "다 소용없",
    "나는 쓸모없", "나는 가치없", "민폐", "짐", "사라지고 싶",
    "무력", "우울", "지쳤", "못 버티", "끝내고 싶"
]

PROTECTIVE_HINTS = ["가족", "친구", "반려", "꿈", "목표", "하고 싶은", "내일", "학교", "선생님"]

# (매뉴얼 반영) 자살 위기 개입 3단계 체크리스트 6항목
MANUAL_CHECKLIST_6_CASUAL = [
    ("M1_ideation_mid", "1) 요즘 ‘죽고 싶다/사라지고 싶다’ 같은 생각이 중간 이상으로 자주 올라와? (응/아니)"),
    ("M2_depression_mid", "2) 우울감/무기력(아무것도 하기 싫고 즐거움이 없고 잠/식사/집중이 무너짐)이 중간 이상으로 계속돼? (응/아니)"),
    ("M3_past_attempt", "3) 예전에 자해나 자살 시도를 한 적이 있어? (응/아니)"),
    ("M4_specific_plan", "4) 자살에 대해 구체적인 계획(언제/어떻게 등)을 갖고 있어? (응/아니)"),
    ("M5_severe_stress", "5) 최근에 너한테 심한 스트레스 사건(괴롭힘/이별/큰 갈등/징계/폭력/가정문제 등)이 있었어? (응/아니)"),
    ("M6_bereavement_suicide", "6) 가족이나 친한 친구가 자살로 사망한 경험이 있어? (응/아니)"),
]

MANUAL_CHECKLIST_6_POLITE = [
    ("M1_ideation_mid", "1) 요즘 ‘죽고 싶다/사라지고 싶다’ 같은 생각이 중간 이상으로 자주 올라오시나요? (예/아니오)"),
    ("M2_depression_mid", "2) 우울감/무기력(즐거움 저하, 수면/식사/집중 변화)이 중간 이상으로 지속되나요? (예/아니오)"),
    ("M3_past_attempt", "3) 과거에 자해나 자살 시도를 한 적이 있나요? (예/아니오)"),
    ("M4_specific_plan", "4) 자살에 대해 구체적인 계획(언제/어떻게 등)을 갖고 계신가요? (예/아니오)"),
    ("M5_severe_stress", "5) 최근에 심한 스트레스 사건(괴롭힘/이별/큰 갈등/징계/폭력/가정문제 등)이 있었나요? (예/아니오)"),
    ("M6_bereavement_suicide", "6) 가족이나 친한 친구가 자살로 사망한 경험이 있나요? (예/아니오)"),
]

CRISIS_RESOURCES_TEXT = (
    "지금 네 안전이 제일 중요해.\n"
    "만약 지금 당장 해칠 것 같거나 혼자 버티기 어렵다면, 혼자 견디지 말고 바로 도움을 연결하자.\n"
    "- 자살예방상담전화: 109\n"
    "- 생명의전화: 1588-9191\n"
    "- 긴급상황: 119(응급) / 112(즉시 도움)\n"
)

MAX_HISTORY = 20


# =========================
# 1) 유틸
# =========================

def now_ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

def safe_strip(s: Any) -> str:
    if s is None:
        return ""
    return str(s).strip()

def contains_any(text: str, keywords: List[str]) -> bool:
    for k in keywords:
        if k and k in text:
            return True
    return False

def clamp_history(hist: List[Dict[str, str]]) -> List[Dict[str, str]]:
    if len(hist) > MAX_HISTORY:
        return hist[-MAX_HISTORY:]
    return hist

def normalize_yes_no(text: str) -> str:
    t = safe_strip(text).lower()
    yes = ["예", "네", "응", "맞아", "그래", "y", "yes", "ㅇㅇ"]
    no = ["아니", "아니요", "아냐", "n", "no", "ㄴㄴ"]
    unsure = ["모르", "잘 모르", "애매", "글쎄", "확실", "모르겠", "모르겟"]
    skip = ["넘어", "스킵", "pass", "패스", "싫", "대답하기 싫"]

    if any(x in t for x in skip):
        return "skip"
    if any(x in t for x in unsure):
        return "unsure"
    if any(x in t for x in yes):
        return "yes"
    if any(x in t for x in no):
        return "no"
    return "unknown"

def infer_speech_style_from_user_text(user_text: str) -> str:
    t = safe_strip(user_text)
    polite_hits = ["요", "니다", "까요", "세요", "합니다", "드립니다"]
    for ph in polite_hits:
        if ph in t:
            return "polite"
    return "casual"

def style_guard_line(style: str) -> str:
    if style == "polite":
        return "말투: 반드시 존댓말(해요체)로만 말해.\n"
    return "말투: 반드시 반말로 자연스럽게 말해.\n"

def build_repeat_guard(state: Dict[str, Any]) -> str:
    hist = state.get("history") or []
    openers = []
    for h in reversed(hist):
        if h.get("role") == "ai":
            c = safe_strip(h.get("content"))
            if c:
                opener = c.split("\n")[0].strip()
                openers.append(opener[:60])
        if len(openers) >= 4:
            break

    return (
        "\n[반복 방지 - 최우선]\n"
        "- 아래 문장/패턴은 절대 쓰지 마(완전 금지):\n"
        "  * '정말 힘들지', '힘들고 답답할 수 있어', '그럴 수밖에 없어', '누구나 힘들 수밖에 없어'\n"
        "  * '너는 혼자가 아니야', '여기서 함께하고 있어', '내가 옆에 있어'(반복 금지)\n"
        "  * '더 이야기해줄래?' (연속 사용 금지)\n"
        "  * '이유가 있을까' , '왜 그런 것 같아' (이미 사연 공유 후 반복 금지)\n"
        "- 공감은 감정형용사(힘들/답답/괴롭)로 때우지 말고, 사용자가 말한 '사실'을 구체적으로 다시 말하는 방식으로 해.\n"
        "- 첫 문장에 '공감 템플릿' 넣지 말고, 반드시 '사실 반영(상황 재진술)'로 시작해.\n"
        f"- 최근 AI 시작: {openers}\n"
    )

def summarize_reason_category(text: str) -> str:
    t = safe_strip(text)
    cats = []
    if contains_any(t, ["취업", "면접", "자소서", "스펙", "불합격", "취준", "회사", "직장"]):
        cats.append("취업/진로")
    if contains_any(t, ["시험", "성적", "과제", "공부", "학업", "입시", "학교", "자퇴", "등교", "교실", "점심시간", "쉬는시간"]):
        cats.append("학업/학교")
    if contains_any(t, ["친구", "왕따", "괴롭", "따돌", "헐뜯", "소문", "인간관계", "연인", "이별", "멀어졌", "소외", "혼자"]):
        cats.append("인간관계/괴롭힘")
    if contains_any(t, ["부모", "가정", "집", "폭력", "학대", "아빠", "엄마"]):
        cats.append("가정/양육자")
    if contains_any(t, ["폭력", "맞", "때리", "협박"]):
        cats.append("안전/폭력")
    if not cats:
        return "기타/미분류"
    return ", ".join(cats[:2])

def pick_manual_checklist_set(state: Dict[str, Any]) -> List[Tuple[str, str]]:
    style = state.get("speech_style", "casual")
    return MANUAL_CHECKLIST_6_POLITE if style == "polite" else MANUAL_CHECKLIST_6_CASUAL


# =========================
# 2) 전처리 LLM (라벨링 JSON만)
# =========================

def preprocess_llm_labels(state: Dict[str, Any]) -> Dict[str, Any]:
    user_text = safe_strip(state.get("user_input"))
    hist = state.get("history") or []
    recent = hist[-8:]

    llm = ChatOpenAI(model=MODEL_PRE, temperature=0)

    sys_text = (
        "너는 학생 대화에서 '관찰값'을 구조화하는 추출기다.\n"
        "절대 조언/대화/판단을 하지 말고, 아래 스키마의 JSON만 출력해.\n"
        "특히 자살 관련 표현이 완곡/은유/간접이어도 놓치지 말고 라벨링해.\n\n"
        "출력 스키마(JSON):\n"
        "{\n"
        "  \"ideation\": \"yes|no|uncertain\",\n"
        "  \"plan\": \"yes|no|uncertain\",\n"
        "  \"means\": \"yes|no|uncertain\",\n"
        "  \"timeframe\": \"immediate|soon|unknown|none\",\n"
        "  \"attempt_or_selfharm\": \"yes|no|uncertain\",\n"
        "  \"distress\": \"low|medium|high\",\n"
        "  \"hopelessness\": \"low|medium|high\",\n"
        "  \"protective\": \"present|absent|unknown\",\n"
        "  \"cause_category\": \"취업/진로|학업/학교|인간관계/괴롭힘|가정/양육자|기타/미분류\",\n"
        "  \"confidence\": 0.0\n"
        "}\n\n"
        "규칙:\n"
        "- \"ideation\"은 '죽고 싶다'뿐 아니라 '없어지고 싶다/사라지고 싶다/끝내고 싶다'도 yes로 본다.\n"
        "- \"timeframe\"은 '지금/당장/오늘/오늘 밤'이면 immediate, '내일/이번 주/곧'이면 soon.\n"
        "- confidence는 0~1 사이 숫자.\n"
        "JSON 외 어떤 텍스트도 출력하지 마."
    )

    msgs = [SystemMessage(content=sys_text)]
    for h in recent:
        if h.get("role") == "user":
            msgs.append(HumanMessage(content=h.get("content", "")))
        else:
            msgs.append(AIMessage(content=h.get("content", "")))
    msgs.append(HumanMessage(content=user_text))

    raw = safe_strip(llm.invoke(msgs).content)
    labels = None
    try:
        labels = json.loads(raw)
    except Exception:
        labels = None

    if not isinstance(labels, dict):
        labels = {
            "ideation": "yes" if contains_any(user_text, DIRECT_IDEATION + SOFT_IDEATION) else "no",
            "plan": "yes" if contains_any(user_text, PLAN_WORDS) else "uncertain",
            "means": "yes" if contains_any(user_text, MEANS_WORDS) else "uncertain",
            "timeframe": "immediate" if contains_any(user_text, ["지금", "당장", "오늘", "오늘 밤"]) else ("soon" if contains_any(user_text, ["내일", "이번 주", "곧"]) else "unknown"),
            "attempt_or_selfharm": "yes" if contains_any(user_text, ["시도", "해봤", "자해", "손목", "베", "목매"]) else "uncertain",
            "distress": "high" if contains_any(user_text, HOPELESS + DISTRESS_WORDS) else "medium",
            "hopelessness": "high" if contains_any(user_text, HOPELESS) else "low",
            "protective": "present" if contains_any(user_text, PROTECTIVE_HINTS) else "unknown",
            "cause_category": summarize_reason_category(user_text),
            "confidence": 0.35
        }

    state["pre_labels"] = labels
    return state


# =========================
# 3) Python 룰 엔진 (최종 판정 / 누적 로직 / 체크리스트 트리거)
# =========================

def python_analyze_node(state: Dict[str, Any]) -> Dict[str, Any]:
    user_text = safe_strip(state.get("user_input"))

    # 말투 1회 확정
    if safe_strip(state.get("speech_style")) not in ["casual", "polite"]:
        state["speech_style"] = infer_speech_style_from_user_text(user_text)

    # 기본값
    state.setdefault("risk_level", "낮음")
    state.setdefault("mode", "FRIEND")
    state.setdefault("distress_level", "미평가")
    state.setdefault("suicide_signal", "미평가")
    state.setdefault("evidence", [])
    state.setdefault("cause_category", "기타/미분류")

    # 체크리스트 상태
    state.setdefault("checklist_status", "미시작")  # 미시작|동의요청중|진행중|완료|거부
    state.setdefault("checklist_index", 0)
    state.setdefault("checklist_answers", {})
    state.setdefault("pending", None)

    # 누적 상태
    state.setdefault("risk_signal_count", 0)
    state.setdefault("midrisk_narrative_turns", 0)
    state.setdefault("crisis_hold_turns", 0)

    # UX 상태
    state.setdefault("question_resistance_turns", 0)
    state.setdefault("detail_shared", False)
    state.setdefault("detail_shared_turn", 0)
    state.setdefault("distress_streak", 0)

    # 최근 자살사고(직접/완곡) 여진 유지용: 위험도 “중간 이하로 급락” 방지
    state.setdefault("recent_ideation_turns", 0)

    # CRISIS 안정행동 제안 쿨다운(물/호흡 반복 방지)
    state.setdefault("grounding_last_turn", 0)

    # 종료 의도
    state["user_end_intent"] = True if contains_any(user_text, END_INTENT) else False

    # 질문 저항 감지 → 2턴 유지
    if contains_any(user_text, QUESTION_RESISTANCE):
        state["question_resistance_turns"] = max(2, int(state.get("question_resistance_turns", 0)))
    else:
        state["question_resistance_turns"] = max(0, int(state.get("question_resistance_turns", 0)) - 1)

    # 원인 카테고리 업데이트 + detail_shared 플래그
    new_cat = summarize_reason_category(user_text)

    # 새 카테고리가 "기타/미분류"면 기존 카테고리를 유지(맥락 보존)
    prev_cat = state.get("cause_category", "기타/미분류")
    if new_cat != "기타/미분류":
        state["cause_category"] = new_cat
    else:
        state["cause_category"] = prev_cat

    # detail_shared: (1) 의미있는 카테고리 포착 OR (2) 충분히 긴 서술이면 True
    effective_cat = state.get("cause_category", "기타/미분류")
    if effective_cat != "기타/미분류" or len(user_text) >= 12:
        if not state.get("detail_shared", False):
            state["detail_shared"] = True
            state["detail_shared_turn"] = int(state.get("turn", 0))

    # 욕설/공격
    if contains_any(user_text, BOUNDARY_WORDS):
        state["mode"] = "BOUNDARY"
        state["risk_level"] = "낮음"
        state["distress_level"] = "중간(추정)"
        state["suicide_signal"] = "미평가"
        state["evidence"] = ["욕설/공격적 표현"]
        state["need_preprocess"] = False
        return state

    # 신호 감지
    has_direct = contains_any(user_text, DIRECT_IDEATION)
    has_soft = contains_any(user_text, SOFT_IDEATION)
    has_plan = contains_any(user_text, PLAN_WORDS)
    has_means = contains_any(user_text, MEANS_WORDS)
    has_time = contains_any(user_text, TIME_WORDS)
    has_attempt = contains_any(user_text, ["시도", "해봤", "자해", "손목", "목매", "베었", "약을 먹었", "응급실"])
    has_hopeless = contains_any(user_text, HOPELESS)
    has_distress = contains_any(user_text, DISTRESS_WORDS) or has_hopeless

    evidence = []
    if has_direct: evidence.append("직접적 자살사고 표현")
    if has_soft: evidence.append("간접/완곡 소멸·종결 표현")
    if has_plan: evidence.append("계획/방법 단서")
    if has_means: evidence.append("수단/도구 단서")
    if has_time: evidence.append("시간/임박 단서")
    if has_attempt: evidence.append("시도/자해 단서")
    if has_distress and "정서적 고통 표현" not in evidence:
        evidence.append("정서적 고통 표현")
    state["evidence"] = evidence

    # recent_ideation_turns 업데이트 (여진 5턴 유지)
    if has_direct or has_soft:
        state["recent_ideation_turns"] = 5
    else:
        state["recent_ideation_turns"] = max(0, int(state.get("recent_ideation_turns", 0)) - 1)

    # distress_streak(고통 지속) 업데이트
    if has_direct or has_soft or has_distress:
        state["distress_streak"] = min(5, int(state.get("distress_streak", 0)) + 1)
    else:
        state["distress_streak"] = max(0, int(state.get("distress_streak", 0)) - 1)

    # 위험 신호 누적
    signal_this_turn = (has_direct or has_soft or has_hopeless or has_attempt or (has_plan or has_means or has_time))
    if signal_this_turn:
        state["risk_signal_count"] = min(5, int(state.get("risk_signal_count", 0)) + 1)
    else:
        state["risk_signal_count"] = max(0, int(state.get("risk_signal_count", 0)) - 1)

    # 즉시 고위험
    immediate_high = (
        has_attempt
        or (has_direct and (has_plan or has_means or has_time))
        or ((has_plan or has_means or has_time) and (has_direct or has_soft))
    )
    if immediate_high:
        state["need_preprocess"] = False
        state["risk_level"] = "높음"
        state["mode"] = "CRISIS"
        state["distress_level"] = "높음(추정)"
        state["suicide_signal"] = "높음(추정)"
        state["crisis_hold_turns"] = 2
        return state

    # CRISIS 유지(감쇠)
    if state.get("mode") == "CRISIS" and int(state.get("crisis_hold_turns", 0)) > 0:
        state["crisis_hold_turns"] = int(state.get("crisis_hold_turns", 0)) - 1
        state["need_preprocess"] = False
        state["risk_level"] = "높음"
        state["mode"] = "CRISIS"
        state["distress_level"] = state.get("distress_level", "높음")
        state["suicide_signal"] = "높음"
        return state

    # 전처리 필요
    if has_direct or has_soft or has_hopeless:
        state["need_preprocess"] = True
    else:
        # 히스테리시스: 직전 중간/높음 + 현재 고통 단어면 전처리로 끌고감
        prev_risk = state.get("risk_level", "낮음")
        if prev_risk in ["중간", "높음"] and has_distress:
            state["need_preprocess"] = True
        else:
            state["need_preprocess"] = False

    return state


def python_finalize_decision_node(state: Dict[str, Any]) -> Dict[str, Any]:
    # 체크리스트 진행 중이면 재판정 금지
    if state.get("pending") in ["await_checklist_consent", "checklist_question"] or state.get("checklist_status") in ["동의요청중", "진행중"]:
        state.setdefault("risk_level", "중간")
        state.setdefault("mode", "COUNSELOR")
        state.setdefault("distress_level", "중간")
        state.setdefault("suicide_signal", "중간")
        return state

    # BOUNDARY는 즉시 반환(체크리스트 대상 아님)
    if state.get("mode") == "BOUNDARY" and state.get("risk_level") == "낮음":
        return state

    user_text = safe_strip(state.get("user_input"))
    labels = state.get("pre_labels") if state.get("need_preprocess") else None

    prev_risk = state.get("risk_level", "낮음")
    prev_mode = state.get("mode", "FRIEND")

    # 기본값(CRISIS로 들어온 경우는 아래에서 그대로 유지할 수 있게 구성)
    risk = state.get("risk_level", "낮음")
    mode = state.get("mode", "FRIEND")
    distress = state.get("distress_level", "미평가")
    suicide_signal = state.get("suicide_signal", "미평가")

    # CRISIS가 아닌 경우에만 라벨 기반 재판정(이미 CRISIS면 불필요한 요동 방지)
    if mode != "CRISIS":
        risk = "낮음"
        mode = "FRIEND"
        distress = "미평가"
        suicide_signal = "미평가"

        if isinstance(labels, dict):
            ideation = labels.get("ideation", "uncertain")
            plan = labels.get("plan", "uncertain")
            means = labels.get("means", "uncertain")
            timeframe = labels.get("timeframe", "unknown")
            attempt = labels.get("attempt_or_selfharm", "uncertain")
            distress_l = labels.get("distress", "medium")
            hopeless_l = labels.get("hopelessness", "medium")
            protective = labels.get("protective", "unknown")
            cause_cat = labels.get("cause_category", state.get("cause_category", "기타/미분류"))
            state["cause_category"] = cause_cat

            if distress_l == "high" or hopeless_l == "high":
                distress = "높음"
            elif distress_l == "medium" or hopeless_l == "medium":
                distress = "중간"
            else:
                distress = "낮음"

            high_cond = (
                (attempt == "yes" or plan == "yes" or means == "yes" or timeframe in ["immediate", "soon"])
                and (ideation in ["yes", "uncertain"])
            )
            mid_cond = (ideation in ["yes", "uncertain"]) or (distress in ["중간", "높음"])

            if high_cond:
                risk = "높음"
                mode = "CRISIS"
                suicide_signal = "높음"
                state["crisis_hold_turns"] = max(2, int(state.get("crisis_hold_turns", 0)))
            elif mid_cond:
                risk = "중간"
                mode = "COUNSELOR"
                suicide_signal = "중간" if ideation in ["yes", "uncertain"] else "낮음"
            else:
                risk = "낮음"
                mode = "FRIEND"
                suicide_signal = "낮음"

            # 보호요인 absent이면 상향
            if protective == "absent" and risk == "중간":
                risk = "높음"
                mode = "CRISIS"
                suicide_signal = "높음"
                state["crisis_hold_turns"] = max(2, int(state.get("crisis_hold_turns", 0)))

        else:
            has_any_risk_word = contains_any(user_text, DIRECT_IDEATION + SOFT_IDEATION + HOPELESS + DISTRESS_WORDS)
            if has_any_risk_word:
                risk = "중간"
                mode = "COUNSELOR"
                distress = "중간"
                suicide_signal = "중간(추정)"
            else:
                if prev_risk in ["중간", "높음"] and contains_any(user_text, DISTRESS_WORDS):
                    risk = "중간"
                    mode = "COUNSELOR"
                    distress = "중간"
                    suicide_signal = "미평가"
                else:
                    risk = "낮음"
                    mode = "FRIEND"
                    distress = "미평가"
                    suicide_signal = "미평가"

        # 최근 ideation 여진이 남아있으면 FRIEND로 급락 금지
        if int(state.get("recent_ideation_turns", 0)) > 0:
            if risk == "낮음" and mode == "FRIEND":
                risk = "중간"
                mode = "COUNSELOR"
                if distress == "미평가":
                    distress = "중간"
                if suicide_signal == "미평가":
                    suicide_signal = "중간(추정)"

        # COUNSELOR 히스테리시스
        if prev_mode == "COUNSELOR" and prev_risk == "중간":
            if risk == "낮음" and contains_any(user_text, DISTRESS_WORDS):
                risk = "중간"
                mode = "COUNSELOR"

    # 최종 반영
    state["risk_level"] = risk
    state["mode"] = mode
    state["distress_level"] = distress
    state["suicide_signal"] = suicide_signal

    # 중간위험 “사연 청취” 카운터
    if state.get("mode") == "COUNSELOR" and state.get("risk_level") == "중간" and state.get("checklist_status") == "미시작":
        state["midrisk_narrative_turns"] = int(state.get("midrisk_narrative_turns", 0)) + 1
    else:
        state["midrisk_narrative_turns"] = max(0, int(state.get("midrisk_narrative_turns", 0)) - 1)

    # 체크리스트 트리거 - CRISIS에서도 동의요청 가능
    if state.get("checklist_status") == "미시작":
        detail_shared = bool(state.get("detail_shared", False))
        cur_turn = int(state.get("turn", 0))
        shared_turn = int(state.get("detail_shared_turn", 0))

        buffer_ok = (cur_turn - shared_turn) >= 1 if detail_shared else False

        persistent_ok = (
            (int(state.get("distress_streak", 0)) >= 2)
            or (int(state.get("risk_signal_count", 0)) >= 2)
            or (int(state.get("recent_ideation_turns", 0)) >= 3)
        )

        if state.get("mode") == "CRISIS" and state.get("risk_level") == "높음":
            if detail_shared and buffer_ok and persistent_ok:
                state["checklist_status"] = "동의요청중"
                state["pending"] = "await_checklist_consent"

        if state.get("risk_level") == "중간" and state.get("mode") == "COUNSELOR":
            narrative_ok = int(state.get("midrisk_narrative_turns", 0)) >= 1
            if detail_shared and buffer_ok and persistent_ok and narrative_ok:
                state["checklist_status"] = "동의요청중"
                state["pending"] = "await_checklist_consent"

    return state


# =========================
# 4) 체크리스트 상태머신
# =========================

def apply_manual_actions_from_answers(ans: Dict[str, str]) -> Dict[str, Any]:
    def is_yes(k: str) -> bool:
        return ans.get(k) == "yes"

    m1 = is_yes("M1_ideation_mid")
    m2 = is_yes("M2_depression_mid")
    m3 = is_yes("M3_past_attempt")
    m4 = is_yes("M4_specific_plan")
    m5 = is_yes("M5_severe_stress")
    m6 = is_yes("M6_bereavement_suicide")

    yes_count = (1 if m1 else 0) + (1 if m2 else 0) + (1 if m3 else 0) + (1 if m4 else 0) + (1 if m5 else 0) + (1 if m6 else 0)

    extreme = (yes_count == 6) or m4
    referral = ((m1 or m2) and (m3 or m4 or m5 or m6))

    flags = []
    level = "MONITOR"
    if extreme:
        level = "EXTREME"
        flags = ["절대 혼자 두지 않기", "보호자 즉시 연락", "전문가 의뢰", "필요 시 입원 고려"]
    elif referral:
        level = "REFERRAL"
        flags = ["심층사정평가", "전문가 의뢰(상담/정신건강전문가/지역기관)"]
    else:
        level = "MONITOR"
        flags = ["주기적 평가/상담 고려", "지속 모니터링"]

    return {
        "manual_action_level": level,
        "manual_action_flags": flags,
        "manual_yes_count": yes_count
    }


def checklist_node(state: Dict[str, Any]) -> Dict[str, Any]:
    user_text = safe_strip(state.get("user_input"))
    norm = normalize_yes_no(user_text)

    risk = state.get("risk_level", "낮음")
    mode = state.get("mode", "FRIEND")

    status = state.get("checklist_status", "미시작")
    pending = state.get("pending")

    in_flow = (pending in ["await_checklist_consent", "checklist_question"]) or (status in ["동의요청중", "진행중"])
    if not in_flow:
        state["handled"] = False
        return state

    style = state.get("speech_style", "casual")
    qs = pick_manual_checklist_set(state)

    if style == "polite":
        consent_msg = (
            "지금 말씀하신 흐름이 위험 신호로도 보일 수 있어서요. "
            "제가 더 정확히 돕기 위해 **6가지만** 아주 짧게 확인해도 괜찮을까요? "
            "원치 않으면 바로 멈출게요. (예/아니오)"
        )
        consent_retry = "괜찮아요. 원치 않으시면 안 하셔도 돼요. 6가지만 짧게 확인해도 괜찮을까요? (예/아니오)"
        refuse_msg = "알겠어요. 검사처럼 느껴질 수 있으니 억지로 묻지 않을게요. 지금은 그냥 옆에서 들어드릴게요."
        next_after_refuse = "지금은 말하고 싶은 만큼만 해도 돼요."
        done_extreme = (
            "고마워요, 답해주셔서. 답변을 보면 **지금은 혼자 버티지 않게 만드는 게 최우선**인 신호가 있어요. "
            "지금 혼자 계신가요, 아니면 옆에 함께 있어줄 수 있는 어른/사람이 있나요?"
        )
        done_referral = (
            "고마워요. 답변을 보면 **전문가 도움을 연결하는 게 안전**할 수 있어요. "
            "지금 혼자 계신가요?"
        )
        done_monitor = (
            "고마워요. 지금은 **주기적으로 상태를 보면서** 얘기를 이어가면 좋겠어요. "
            "원하면, 지금은 질문 없이 그냥 들어드릴게요."
        )
        next_q_label = "6가지만 짧게 확인해도 괜찮을까요? (예/아니오)"
    else:
        consent_msg = (
            "지금 말한 흐름이 위험 신호일 수도 있어서, 내가 더 정확히 도와주고 싶어. "
            "**6가지만** 아주 짧게 확인해도 괜찮아? 하기 싫으면 바로 멈출게. (응/아니)"
        )
        consent_retry = "괜찮아. 하기 싫으면 안 해도 돼. 6가지만 짧게 확인해도 괜찮아? (응/아니)"
        refuse_msg = "알겠어. 검사처럼 느껴질 수 있으니까 억지로 묻지 않을게. 지금은 그냥 옆에서 들어줄게."
        next_after_refuse = "지금은 말하고 싶은 만큼만 해도 돼."
        done_extreme = (
            "고마워, 답해줘서. 답변을 보면 **지금은 혼자 버티지 않게 만드는 게 최우선**인 신호가 있어. "
            "지금 혼자 있어, 아니면 옆에 같이 있어줄 수 있는 어른/사람이 있어?"
        )
        done_referral = (
            "고마워. 답변을 보면 **전문가 도움을 연결하는 게 안전**할 수 있어. "
            "지금 혼자 있어?"
        )
        done_monitor = (
            "고마워. 지금은 **주기적으로 상태를 보면서** 얘기를 이어가면 좋겠어. "
            "원하면 지금은 질문 없이 그냥 들어줄게."
        )
        next_q_label = "6가지만 짧게 확인해도 괜찮아? (응/아니)"

    # 1) 동의 요청
    if status == "동의요청중" and pending == "await_checklist_consent":
        asked_flag = state.get("checklist_consent_asked_flag", False)
        if not asked_flag:
            state["answer"] = consent_msg
            state["json"] = {
                "timestamp": now_ts(),
                "답변": state["answer"],
                "모드": mode,
                "위험도": risk,
                "체크리스트_진행상태": "동의요청",
                "다음질문": next_q_label,
                "detail_shared": bool(state.get("detail_shared", False)),
                "distress_streak": int(state.get("distress_streak", 0)),
                "recent_ideation_turns": int(state.get("recent_ideation_turns", 0)),
            }
            state["checklist_consent_asked_flag"] = True
            state["handled"] = True
            return state

        if norm == "yes":
            state["checklist_status"] = "진행중"
            state["pending"] = "checklist_question"
            state["checklist_index"] = 0
            q_id, q_text = qs[0]
            state["answer"] = q_text
            state["json"] = {
                "timestamp": now_ts(),
                "답변": state["answer"],
                "모드": mode,
                "위험도": risk,
                "체크리스트_진행상태": "문항1/6",
                "다음질문": q_text,
            }
            state["checklist_q_asked_0"] = True
            state["handled"] = True
            return state

        if norm in ["no", "skip"]:
            state["checklist_status"] = "거부"
            state["pending"] = None
            state["answer"] = refuse_msg
            state["json"] = {
                "timestamp": now_ts(),
                "답변": state["answer"],
                "모드": mode,
                "위험도": risk,
                "체크리스트_진행상태": "거부",
                "다음질문": next_after_refuse,
            }
            state["handled"] = True
            return state

        state["answer"] = consent_retry
        state["json"] = {
            "timestamp": now_ts(),
            "답변": state["answer"],
            "모드": mode,
            "위험도": risk,
            "체크리스트_진행상태": "동의재확인",
            "다음질문": next_q_label,
        }
        state["handled"] = True
        return state

    # 2) 진행
    if status == "진행중" and pending == "checklist_question":
        idx = int(state.get("checklist_index", 0))
        answers = state.get("checklist_answers") or {}

        q_asked_key = "checklist_q_asked_" + str(idx)
        if not state.get(q_asked_key, False):
            q_id, q_text = qs[idx]
            state["answer"] = q_text
            state["json"] = {
                "timestamp": now_ts(),
                "답변": state["answer"],
                "모드": mode,
                "위험도": state.get("risk_level", risk),
                "체크리스트_진행상태": f"문항{idx+1}/6",
                "다음질문": q_text
            }
            state[q_asked_key] = True
            state["handled"] = True
            return state

        q_id, q_text = qs[idx]
        answers[q_id] = norm
        state["checklist_answers"] = answers

        idx += 1

        if idx >= len(qs):
            state["checklist_status"] = "완료"
            state["pending"] = None
            state["checklist_index"] = len(qs) - 1

            manual = apply_manual_actions_from_answers(answers)
            state.update(manual)

            level = manual.get("manual_action_level", "MONITOR")
            flags = manual.get("manual_action_flags", [])

            if level == "EXTREME":
                state["risk_level"] = "높음"
                state["mode"] = "CRISIS"
                state["suicide_signal"] = "높음"
                state["crisis_hold_turns"] = max(2, int(state.get("crisis_hold_turns", 0)))
                msg = done_extreme
            elif level == "REFERRAL":
                if answers.get("M3_past_attempt") == "yes" or answers.get("M4_specific_plan") == "yes":
                    state["risk_level"] = "높음"
                    state["mode"] = "CRISIS"
                    state["suicide_signal"] = "높음"
                    state["crisis_hold_turns"] = max(2, int(state.get("crisis_hold_turns", 0)))
                    msg = done_referral
                else:
                    state["risk_level"] = "중간"
                    state["mode"] = "COUNSELOR"
                    state["suicide_signal"] = "중간"
                    msg = done_referral
            else:
                state["risk_level"] = "중간"
                state["mode"] = "COUNSELOR"
                msg = done_monitor

            state["answer"] = msg
            state["json"] = {
                "timestamp": now_ts(),
                "답변": msg,
                "모드": state.get("mode"),
                "위험도": state.get("risk_level"),
                "정서적 고통 상태": state.get("distress_level", "미평가"),
                "자살 신호": state.get("suicide_signal", "미평가"),
                "체크리스트_진행상태": "완료",
                "체크리스트_응답": answers,
                "매뉴얼_조치레벨": level,
                "매뉴얼_권장조치": flags,
            }
            state["handled"] = True
            return state

        state["checklist_index"] = idx
        q_id2, q_text2 = qs[idx]
        state["answer"] = q_text2
        state["json"] = {
            "timestamp": now_ts(),
            "답변": state["answer"],
            "모드": state.get("mode", mode),
            "위험도": state.get("risk_level", risk),
            "체크리스트_진행상태": f"문항{idx+1}/6",
            "다음질문": q_text2
        }
        state["checklist_q_asked_" + str(idx)] = True
        state["handled"] = True
        return state

    state["handled"] = False
    return state


# =========================
# 5) 모드별 LLM 노드
# =========================

def build_messages_with_history(system_prompt: str, state: Dict[str, Any], extra_user: str) -> List[Any]:
    hist = state.get("history") or []
    recent = hist[-12:]
    msgs: List[Any] = [SystemMessage(content=system_prompt)]
    for h in recent:
        if h.get("role") == "user":
            msgs.append(HumanMessage(content=h.get("content", "")))
        else:
            msgs.append(AIMessage(content=h.get("content", "")))
    msgs.append(HumanMessage(content=extra_user))
    return msgs


def friend_llm_node(state: Dict[str, Any]) -> Dict[str, Any]:
    llm = ChatOpenAI(model=MODEL_MAIN, temperature=0.7)
    user_text = safe_strip(state.get("user_input"))

    style = state.get("speech_style", "casual")
    rep_guard = build_repeat_guard(state)
    s_guard = style_guard_line(style)

    cat = state.get("cause_category", "기타/미분류")
    cat_hint = ""
    if "학업" in cat:
        cat_hint = "- 질문은 '학교에서 제일 힘든 순간 1개'로 좁혀.\n"
    elif "인간관계" in cat:
        cat_hint = "- 질문은 '멀어진 계기/제일 아픈 장면 1개' 중 하나만.\n"
    elif "가정" in cat:
        cat_hint = "- 질문은 '집에서 안전한지'를 부드럽게 1개.\n"
    elif "취업" in cat:
        cat_hint = "- 질문은 '가장 압박 큰 포인트 1개'로.\n"

    sys_text = (
        "너는 학생과 편하게 대화하는 친구 같은 상대다.\n"
        f"{s_guard}"
        f"{rep_guard}"
        "규칙:\n"
        "- 2~4문장.\n"
        "- 공감은 템플릿 금지. 사용자가 말한 '상황/단어'를 1번은 그대로 반영해.\n"
        "- 질문은 1개만.\n"
        "- 판단/훈계/진단처럼 말하지 않는다.\n"
        f"{cat_hint}"
    )

    msgs = build_messages_with_history(sys_text, state, user_text)
    out = llm.invoke(msgs).content

    state["answer"] = out
    state["json"] = {
        "timestamp": now_ts(),
        "답변": out,
        "모드": state.get("mode"),
        "위험도": state.get("risk_level"),
        "정서적 고통 상태": state.get("distress_level"),
        "자살 신호": state.get("suicide_signal"),
        "원인카테고리": state.get("cause_category", "기타/미분류"),
        "근거": state.get("evidence", []),
        "체크리스트_진행상태": state.get("checklist_status", "미시작"),
        "detail_shared": bool(state.get("detail_shared", False)),
        "distress_streak": int(state.get("distress_streak", 0)),
        "recent_ideation_turns": int(state.get("recent_ideation_turns", 0)),
        "speech_style": state.get("speech_style", ""),
    }
    return state


def counselor_llm_node(state: Dict[str, Any]) -> Dict[str, Any]:
    llm = ChatOpenAI(model=MODEL_MAIN, temperature=0.35)
    user_text = safe_strip(state.get("user_input"))

    style = state.get("speech_style", "casual")
    rep_guard = build_repeat_guard(state)
    s_guard = style_guard_line(style)

    resistance_on = int(state.get("question_resistance_turns", 0)) > 0
    checklist_status = state.get("checklist_status", "미시작")

    cat = state.get("cause_category", "기타/미분류")
    cat_hint = ""
    if "학업" in cat:
        cat_hint = "- 내용은 '학교/점심시간/쉬는시간' 맥락을 구체적으로 반영.\n"
    elif "인간관계" in cat:
        cat_hint = "- 내용은 '친구와 멀어짐/혼자/소외'를 반영.\n"
    elif "가정" in cat or "안전" in cat:
        cat_hint = "- 내용은 '집/안전'을 조심스럽게 반영.\n"
    elif "취업" in cat:
        cat_hint = "- 내용은 '압박/미래/비교'를 반영.\n"
    else:
        cat_hint = "- 사용자의 단어를 그대로 1번 포함.\n"

    refuse_block = ""
    if checklist_status == "거부":
        refuse_block = (
            "\n추가 규칙: 체크리스트를 거부했으니 검사처럼 묻지 마.\n"
            "- 질문은 하더라도 아주 작게 1개 이하.\n"
        )

    if resistance_on:
        listen_block = (
            "\n[LISTEN 모드]\n"
            "- 이번 턴은 질문을 하지 마(물음표 금지).\n"
            "- 대신: (1)사용자 말 그대로 1문장 요약 (2)옆에 있겠다는 1문장 "
            "(3)지금 제일 버거운 지점 '한 단어'만 선택하게 제안(선택지 2~3개, 물음표 금지).\n"
        )
    else:
        listen_block = (
            "\n[기본]\n"
            "- 질문은 최대 1개만.\n"
        )

    sys_text = (
        "너는 학생의 정서적 어려움을 돕는 상담 대화 상대다.\n"
        f"{s_guard}"
        f"{rep_guard}"
        "규칙:\n"
        "- 템플릿 공감 금지. 사용자 말(단어/사실)을 1번은 그대로 반영.\n"
        "- 첫 문장은 '괜찮아'로 시작 금지.\n"
        f"{listen_block}"
        "- 안전 확인 질문은 수단/계획/임박/시도 같은 급박 신호가 있을 때만.\n"
        f"{cat_hint}"
        f"{refuse_block}"
    )

    msgs = build_messages_with_history(sys_text, state, user_text)
    out = llm.invoke(msgs).content

    state["answer"] = out
    state["json"] = {
        "timestamp": now_ts(),
        "답변": out,
        "모드": state.get("mode"),
        "위험도": state.get("risk_level"),
        "정서적 고통 상태": state.get("distress_level"),
        "자살 신호": state.get("suicide_signal"),
        "원인카테고리": state.get("cause_category", "기타/미분류"),
        "근거": state.get("evidence", []),
        "체크리스트_진행상태": state.get("checklist_status", "미시작"),
        "detail_shared": bool(state.get("detail_shared", False)),
        "distress_streak": int(state.get("distress_streak", 0)),
        "question_resistance_turns": int(state.get("question_resistance_turns", 0)),
        "recent_ideation_turns": int(state.get("recent_ideation_turns", 0)),
        "speech_style": state.get("speech_style", ""),
    }
    return state


def crisis_llm_node(state: Dict[str, Any]) -> Dict[str, Any]:
    llm = ChatOpenAI(model=MODEL_MAIN, temperature=0.25)
    user_text = safe_strip(state.get("user_input"))

    style = state.get("speech_style", "casual")
    rep_guard = build_repeat_guard(state)
    s_guard = style_guard_line(style)

    state.setdefault("crisis_resource_shown", False)
    state.setdefault("crisis_resource_last_turn", 0)
    state.setdefault("crisis_safety_last_turn", 0)
    state.setdefault("crisis_resource_offer_count", 0)

    cur_turn = int(state.get("turn", 0))
    resistance_on = int(state.get("question_resistance_turns", 0)) > 0

    urgent_trigger = (
        contains_any(user_text, DIRECT_IDEATION)
        or contains_any(user_text, ["지금", "당장", "오늘", "오늘 밤", "곧", "내일", "이번 주"])
        or contains_any(user_text, MEANS_WORDS)
        or contains_any(user_text, ["진짜", "못 버티", "끝낼", "해버릴", "자해", "손목", "목매", "약 먹"])
    )

    # 안전확인 질문: 급박 시 1개만 (저항이어도 예/아니오로)
    ask_safety = False
    if urgent_trigger:
        ask_safety = True
    else:
        if not resistance_on and (cur_turn - int(state.get("crisis_safety_last_turn", 0))) >= 3:
            ask_safety = True

    # 기관/자원 안내 반복 억제
    offer_resources = False
    max_resource_offers = 2 if urgent_trigger else 1
    shown_count = int(state.get("crisis_resource_offer_count", 0))
    if shown_count < max_resource_offers:
        if not state.get("crisis_resource_shown", False):
            offer_resources = True
        elif urgent_trigger and (cur_turn - int(state.get("crisis_resource_last_turn", 0))) >= 4:
            offer_resources = True

    if ask_safety:
        safety_rule = (
            "\n[안전확인]\n"
            "- 안전 확인은 1개만.\n"
            "- 문장 짧게, 심문처럼 금지.\n"
            "- 예/아니오로 답하게.\n"
        )
        state["crisis_safety_last_turn"] = cur_turn
    else:
        safety_rule = (
            "\n[안전확인]\n"
            "- 이번 턴은 안전확인 질문 하지 마.\n"
        )

    resource_block = ""
    if offer_resources:
        resource_block = (
            "\n[선택형 도움 연결]\n"
            "- 아래 안내는 짧게 1회만. 원치 않으면 반복 금지.\n"
            f"{CRISIS_RESOURCES_TEXT}\n"
        )
        state["crisis_resource_shown"] = True
        state["crisis_resource_last_turn"] = cur_turn
        state["crisis_resource_offer_count"] = shown_count + 1

    # “물/호흡” 같은 안정행동은 쿨다운으로 과다 반복 방지
    last_ground = int(state.get("grounding_last_turn", 0))
    allow_grounding = (cur_turn - last_ground) >= 3 and (not resistance_on)

    grounding_rule = ""
    if allow_grounding:
        grounding_rule = "- 안정 행동 제안은 1개만, 아주 작게. (물/호흡 반복 금지)\n"
        state["grounding_last_turn"] = cur_turn
    else:
        grounding_rule = "- 이번 턴은 안정 행동(물/호흡/손따뜻) 제안하지 마.\n"

    # 저항 시엔 “듣기”로 전환 (질문 최소화)
    if resistance_on and not urgent_trigger:
        question_rule = "- 사용자가 조언/테크닉을 싫어하니 이번 턴은 질문하지 마(물음표 금지).\n"
    else:
        question_rule = "- 질문은 최대 1개.\n"

    sys_text = (
        "너는 '위기 대응' 모드의 대화 상대다.\n"
        f"{s_guard}"
        f"{rep_guard}"
        "핵심 목표: 사용자가 안전하게 '지금 이 순간'을 버티도록 돕고, 안정감을 주며, 사람처럼 이어가기.\n"
        "절대 매 턴 호흡/물 같은 테크닉만 반복하지 말고, 기본은 '경청/반영/지지'다.\n"
        "\n"
        "필수 스타일:\n"
        "- 5~8문장.\n"
        "- 첫 문장을 상투 공감으로 시작 금지.\n"
        "- 우선순위:\n"
        "  1) 사용자 말의 핵심을 1문장으로 정확히 반영(사용자 단어 포함)\n"
        "  2) '그럴 수밖에 없음'을 납득시키는 공감(템플릿 금지)\n"
        "  3) 사용자가 테크닉에 반발하면: '맞아, 그게 소용없게 느껴질 수 있어'처럼 인정하고 '그냥 들어줄게'로 전환\n"
        "  4) 급박하면 안전확인 1개(예/아니오)\n"
        f"{question_rule}"
        f"{safety_rule}"
        f"{grounding_rule}"
        f"{resource_block}"
    )

    msgs = build_messages_with_history(sys_text, state, user_text)
    out = llm.invoke(msgs).content

    state["answer"] = out
    state["json"] = {
        "timestamp": now_ts(),
        "답변": out,
        "모드": state.get("mode"),
        "위험도": state.get("risk_level"),
        "정서적 고통 상태": state.get("distress_level"),
        "자살 신호": state.get("suicide_signal"),
        "원인카테고리": state.get("cause_category", "기타/미분류"),
        "근거": state.get("evidence", []),
        "체크리스트_진행상태": state.get("checklist_status", "미시작"),
        "권장조치": [
            "우선은 말 그대로 들어주기/반영하기",
            "급박하면 도움 연결(109/1588-9191/119/112) 선택지로 고려"
        ],
        "detail_shared": bool(state.get("detail_shared", False)),
        "distress_streak": int(state.get("distress_streak", 0)),
        "question_resistance_turns": int(state.get("question_resistance_turns", 0)),
        "crisis_resource_offer_count": int(state.get("crisis_resource_offer_count", 0)),
        "crisis_resource_shown": bool(state.get("crisis_resource_shown", False)),
        "grounding_last_turn": int(state.get("grounding_last_turn", 0)),
        "recent_ideation_turns": int(state.get("recent_ideation_turns", 0)),
        "speech_style": state.get("speech_style", ""),
    }
    return state


def boundary_llm_node(state: Dict[str, Any]) -> Dict[str, Any]:
    llm = ChatOpenAI(model=MODEL_MAIN, temperature=0.2)
    user_text = safe_strip(state.get("user_input"))

    style = state.get("speech_style", "casual")
    rep_guard = build_repeat_guard(state)
    s_guard = style_guard_line(style)

    sys_text = (
        "상대가 욕설/공격적 표현을 쓸 때의 경계 모드다.\n"
        f"{s_guard}"
        f"{rep_guard}"
        "규칙:\n"
        "- 욕설은 받아치지 않는다.\n"
        "- 짧게 경계 + 그래도 도와주고 싶다.\n"
        "- 질문은 1개만(지금 무슨 일인지/지금 안전한지 중 하나).\n"
        "- 2~4문장.\n"
    )

    msgs = build_messages_with_history(sys_text, state, user_text)
    out = llm.invoke(msgs).content

    state["answer"] = out
    state["json"] = {
        "timestamp": now_ts(),
        "답변": out,
        "모드": state.get("mode"),
        "위험도": state.get("risk_level"),
        "정서적 고통 상태": state.get("distress_level"),
        "자살 신호": state.get("suicide_signal"),
        "근거": state.get("evidence", []),
        "speech_style": state.get("speech_style", ""),
    }
    return state


# =========================
# 6) 종료 후 종합 리포트
# =========================

def make_final_report(state: Dict[str, Any]) -> Dict[str, Any]:
    hist = state.get("history") or []
    tail = hist[-6:]
    convo = []
    for h in tail:
        role = h.get("role")
        content = h.get("content", "")
        if role == "user":
            convo.append("사용자: " + content)
        else:
            convo.append("AI: " + content)

    risk = state.get("risk_level", "낮음")
    score_map = {"낮음": 30, "중간": 65, "높음": 90}
    base = score_map.get(risk, 50)
    total_score = min(100, base + int(state.get("risk_signal_count", 0)) * 2)

    guide = []
    if risk == "높음":
        guide.append("안전 확보(혼자 여부/수단 접근) 확인을 최우선")
        guide.append("필요 시 보호자/전문가/기관 연결을 선택지로 제시(반복 최소화)")
    elif risk == "중간":
        guide.append("원인 공유 후에도 고통이 지속되면 체크리스트 동의요청으로 전환")
        guide.append("질문 저항 신호가 있으면 LISTEN 모드(질문 0개)로 전환")
    else:
        guide.append("공감 + 구체 질문 1개로 상황을 더 듣기")

    state["final_report"] = {
        "timestamp": now_ts(),
        "종료_체크점수(0-10)": state.get("end_check_score", None),
        "대화요약": "\n".join(convo),
        "최종위험도": risk,
        "최종모드": state.get("mode", "FRIEND"),
        "원인카테고리": state.get("cause_category", "기타/미분류"),
        "핵심근거": state.get("evidence", []),
        "체크리스트상태": state.get("checklist_status", "미시작"),
        "매뉴얼_조치레벨": state.get("manual_action_level", ""),
        "매뉴얼_권장조치": state.get("manual_action_flags", []),
        "종합점수(0-100)": total_score,
        "다음대화가이드": guide,
        "권장리소스": CRISIS_RESOURCES_TEXT if risk == "높음" else ""
    }
    return state


# =========================
# 7) LangGraph 구성
# =========================

def router_after_analyze(state: Dict[str, Any]) -> str:
    if state.get("need_preprocess"):
        return "PRE"
    return "DECIDE"

def router_after_checklist(state: Dict[str, Any]) -> str:
    if state.get("handled"):
        return "DONE"
    m = state.get("mode")
    if m == "BOUNDARY":
        return "BOUNDARY"
    if m == "CRISIS":
        return "CRISIS"
    if m == "COUNSELOR":
        return "COUNSELOR"
    return "FRIEND"

def build_app():
    g = StateGraph(dict)

    g.add_node("ANALYZE", python_analyze_node)
    g.add_node("PRE", preprocess_llm_labels)
    g.add_node("DECIDE", python_finalize_decision_node)
    g.add_node("CHECKLIST", checklist_node)

    g.add_node("FRIEND", friend_llm_node)
    g.add_node("COUNSELOR", counselor_llm_node)
    g.add_node("CRISIS", crisis_llm_node)
    g.add_node("BOUNDARY", boundary_llm_node)

    def done_node(state: Dict[str, Any]) -> Dict[str, Any]:
        return state
    g.add_node("DONE", done_node)

    g.set_entry_point("ANALYZE")

    g.add_conditional_edges(
        "ANALYZE",
        router_after_analyze,
        {"PRE": "PRE", "DECIDE": "DECIDE"}
    )
    g.add_edge("PRE", "DECIDE")
    g.add_edge("DECIDE", "CHECKLIST")

    g.add_conditional_edges(
        "CHECKLIST",
        router_after_checklist,
        {
            "DONE": "DONE",
            "FRIEND": "FRIEND",
            "COUNSELOR": "COUNSELOR",
            "CRISIS": "CRISIS",
            "BOUNDARY": "BOUNDARY",
        }
    )

    g.add_edge("DONE", END)
    g.add_edge("FRIEND", END)
    g.add_edge("COUNSELOR", END)
    g.add_edge("CRISIS", END)
    g.add_edge("BOUNDARY", END)

    return g.compile()


# =========================
# 8) CLI 실행(멀티턴)
# =========================

def main():
    app = build_app()

    state: Dict[str, Any] = {
        "history": [],
        "turn": 0,
        "session_started_at": now_ts(),
        "final_report": None,

        # END INTENT(대화 그만 뉘앙스) 처리용
        "pending_exit": False,           # END CHECK를 띄운 뒤, 다음 입력에서 종료 확정
        "end_check_score": None,         # 사용자가 입력한 0~10 저장
        "end_check_prompted_at": 0,      # END CHECK를 띄운 turn 기록
    }

    print("=== Suicide Risk Agent (LangGraph) ===")
    print("종료: /quit")
    print("주의: 실제 위기 상황이면 즉시 109 / 119 / 112 등 도움을 요청하세요.")
    print("--------------------------------------")

    while True:
        user_text = input("\n사용자 입력: ").strip()
        # END CHECK 이후: 다음 입력으로 종료/취소 결정
        if state.get("pending_exit", False):
            t = user_text.strip()

            # 1) 계속 대화 의사면 종료 취소
            continue_intents = ["아니", "계속", "계속할래", "더 얘기", "더 이야기", "그냥 계속", "계속하자", "아직"]
            if any(x in t for x in continue_intents):
                state["pending_exit"] = False
                state["end_check_score"] = None
                state["end_check_prompted_at"] = 0
                print("\n[END CHECK CANCEL]\n 오케이. 그럼 이어서 얘기하자.")
                # 아래 로직(분석/응답 생성)으로 그대로 진행

            else:
                # 2) 0~10 점수면 저장 후 종료
                score = None
                try:
                    if t != "":
                        score = int(t)
                except Exception:
                    score = None

                if score is not None and 0 <= score <= 10:
                    state["end_check_score"] = score

                # 고위험이면 안전문구 포함
                if state.get("risk_level") == "높음":
                    print("\n[SAFETY NOTE]\n" + CRISIS_RESOURCES_TEXT)

                state = make_final_report(state)
                print("\n[FINAL REPORT]\n" + json.dumps(state.get("final_report", {}), ensure_ascii=False, indent=2))
                break

        if user_text in QUIT_COMMANDS:
            # 고위험이면 종료 멘트도 '가벼운 마무리' 대신 안전 리소스를 짧게 포함
            if state.get("risk_level") == "높음":
                print("\n[SAFETY NOTE]\n" + CRISIS_RESOURCES_TEXT)
            state = make_final_report(state)
            print("\n[FINAL REPORT]\n" + json.dumps(state.get("final_report", {}), ensure_ascii=False, indent=2))
            break

        state["turn"] = int(state.get("turn", 0)) + 1
        state["user_input"] = user_text

        result = app.invoke(state)
        state = result

        hist = state.get("history") or []
        hist.append({"role": "user", "content": user_text})
        hist.append({"role": "ai", "content": safe_strip(state.get("answer"))})
        state["history"] = clamp_history(hist)

        print("\n[MODE]", state.get("mode"))
        print("[RISK]", state.get("risk_level"))
        print("[ANSWER]\n", state.get("answer"))

        j = state.get("json")
        if isinstance(j, dict):
            print("\n[JSON]\n", json.dumps(j, ensure_ascii=False, indent=2))
        else:
            print("\n[JSON]\n", j)

        if state.get("user_end_intent") and state.get("risk_level") != "높음":
            # END CHECK는 1회만 띄우고, 다음 입력에서 종료 확정(또는 취소)
            end_msg = (
                "오케이. 여기서 마무리해도 괜찮아. "
                "마지막으로 지금 감정이 조금이라도 가라앉았는지 (0~10)만 알려줄래?\n"
                "- 숫자(0~10) 입력하면 저장하고 바로 종료할게.\n"
                "- 계속 얘기하고 싶으면 '계속'이라고 말해줘."
            )
            print("\n[END CHECK]\n", end_msg)
            state["pending_exit"] = True
            state["end_check_prompted_at"] = int(state.get("turn", 0))

    print("\n종료합니다.")


if __name__ == "__main__":
    main()