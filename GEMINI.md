---
description: UI/UX, 디자인 시스템, 최신 웹 표준 및 접근성 작업 규칙
---

# UI & Design Guidelines

웹/프론트엔드 또는 UI 디자인 작업을 진행할 때는 아래 기준과 설치된 스킬을 우선 참고한다.

1. **디자인 시스템 일관성 (`DESIGN.md`)**
   - UI를 설계하거나 수정하기 전에 프로젝트 루트의 `DESIGN.md`를 먼저 읽고 색상, 타이포그래피, 간격, 글래스모피즘/컴포넌트 규칙을 준수한다.
   - 기존 코드나 참고 사이트에서 디자인 시스템을 새로 추출해야 할 때는 `extract-design-md` 스킬을 사용한다.

2. **디자인 기획 & 프롬프트 고도화**
   - 요구사항이 추상적이거나 간단한 경우 `enhance-prompt` 스킬로 구조화된 디자인 명세로 구체화한 뒤 구현한다.
   - 레이아웃, 타이포그래피, 시각적 완성도는 `gemini-frontend-design`과 `web-design-principles` 스킬을 함께 따른다.

3. **최신 웹 표준 & 반응형 구현**
   - HTML/CSS/클라이언트 인터랙션(모달, 팝오버, 스크롤 애니메이션, 뷰 전환, 컨테이너 쿼리 등) 구현 전 `modern-web-guidance` 스킬로 최신 표준 패턴을 확인한다.
   - PC·태블릿·모바일 반응형은 콘텐츠 기준 브레이크포인트, 모바일 퍼스트, Flexbox/Grid/Container Queries 원칙을 따른다.

4. **접근성(A11y) 및 시각 검증**
   - 구현 후 Chrome DevTools MCP 및 `a11y-debugging` 스킬로 시맨틱 HTML, 키보드 포커스, 색상 대비, 가독성을 점검한다.

## Design system (getdesign.md — Al Jazeera)
- Follow `DESIGN.md` at the repository root and `design-tokens.json` for color, type, spacing, shapes and components. Avoid arbitrary hard-coded colors or font values outside the design tokens.
- Where `DESIGN.md` gets in the way of the audience (elderly/senior Keirin TV broadcast viewers), keep its colors and typography while using the large opaque 1080p On-Air broadcast sizing defined in the KeirinTracker adaptation section of `DESIGN.md`.
- Before finishing UI or broadcast overlay work, verify the result against `DESIGN.md` and readability for senior viewers.
