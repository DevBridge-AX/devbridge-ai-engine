# 파트너 SDK 빠른 시작

## 1. 소개

파트너 SDK는 파트너사가 주문 조회와 재고 동기화 API를 쉽게 호출하도록 제공하는 클라이언트 라이브러리다. 인증 갱신, 재시도, 서명 생성을 SDK가 대신 처리한다. 이 문서는 설치부터 첫 호출까지의 순서를 설명한다.

### 1.1 준비물

파트너 포털에서 발급받은 클라이언트 ID와 비밀키가 필요하다. 비밀키는 서버 환경 변수로만 보관하고 코드 저장소에 넣지 않는다. 샌드박스 환경 주소는 `sandbox.partner.internal.example`이다.

## 2. 지원 환경

| 언어 | 최소 버전 | 패키지 이름 | 현재 SDK 버전 |
|---|---|---|---|
| Python | 3.10 | ddb-partner | 2.4.1 |
| Node.js | 18 | @ddb/partner | 3.1.0 |
| Java | 17 | ddb-partner-java | 1.9.2 |

표에 없는 언어는 REST API를 직접 호출해야 한다. 최소 버전 미만에서는 설치는 되어도 동작을 보장하지 않는다.

## 3. 설치

### 3.1 Python

```bash
# 가상환경을 만들고 SDK를 설치한다
python -m venv .venv
source .venv/bin/activate
pip install ddb-partner==2.4.1
```

설치 후 `python -c "import ddb_partner"`가 오류 없이 끝나면 정상이다.

## 4. 첫 호출

클라이언트는 환경 변수에서 인증 정보를 읽는다. 아래 예시는 최근 하루 동안의 주문 목록을 조회한다.

```python
import os
from ddb_partner import PartnerClient

client = PartnerClient(
    client_id=os.environ["PARTNER_CLIENT_ID"],
    client_secret=os.environ["PARTNER_CLIENT_SECRET"],
    base_url="https://sandbox.partner.internal.example",
    timeout_seconds=12,
)
orders = client.orders.list(since_hours=24, page_size=50)
```

`page_size`의 최대값은 200이며, 초과하면 `INVALID_PAGE_SIZE` 오류가 난다. 응답은 `next_cursor` 값이 비어 있을 때까지 이어서 조회한다.

## 5. 오류 처리

SDK는 일시적인 오류를 자동으로 재시도한다. 재시도 후에도 실패하면 `PartnerApiError`가 발생하며 `code`와 `request_id`를 포함한다.

### 5.1 재시도 정책

네트워크 오류와 5xx 응답은 최대 3회, 간격 1초 2초 4초로 재시도한다. 4xx 응답은 재시도하지 않는다. 429 응답은 `Retry-After` 값을 따른다.

### 5.2 문의

해결되지 않는 오류는 `request_id`와 발생 시각을 담아 `partner-support@example.com`으로 보낸다. 담당 엔지니어 윤하린이 영업일 기준 1일 안에 회신한다.

## 6. 운영 전환

샌드박스에서 검증을 마친 뒤 포털에서 운영 키를 발급받아 `base_url`을 운영 주소로 바꾼다. 운영 전환 전에 웹훅 수신 주소와 서명 검증 코드를 확인한다. 전환 후 첫 24시간은 오류 로그를 집중해서 확인한다.

## 7. 자주 묻는 질문

### 7.1 서명 검증은 어떻게 하는가

웹훅 요청에는 `X-Partner-Signature` 헤더가 붙는다. SDK의 `verify_signature` 함수에 본문 원문과 헤더 값을 넘기면 검증된다. 본문을 파싱한 뒤 다시 직렬화한 값으로 검증하면 실패하므로 반드시 원문 바이트를 사용한다.

### 7.2 시각 형식

모든 시각 값은 UTC 기준 ISO 8601 형식이다. 한국 시간으로 표시하려면 호출하는 쪽에서 변환한다. `since_hours`와 같은 상대 시간 인자는 서버 시각을 기준으로 계산한다.

### 7.3 버전 정책

SDK는 주 버전이 바뀔 때만 호환성이 깨진다. 보안 패치는 같은 주 버전 안에서 배포되며, 패치 공지는 포털 공지 화면과 담당자 이메일로 전달한다. 오래된 주 버전은 신규 주 버전 출시 후 12개월 동안 지원한다.

## 8. 변경 이력

### 8.1 Python SDK 2.4 계열

2.4.0에서 `orders.list`의 `since_hours` 인자가 추가되었다. 2.4.1에서는 토큰 갱신 중 동시 호출이 중복 갱신을 일으키던 문제를 고쳤다. 업그레이드 시 코드 수정은 필요하지 않다.

### 8.2 알려진 제한

한 번에 보낼 수 있는 재고 동기화 항목은 최대 500개다. 그보다 많으면 여러 번에 나누어 호출한다. 동기화 호출은 파트너 키 하나당 초당 5회까지 허용된다.

## 9. 참고

포털의 문서 화면에는 모든 엔드포인트의 요청과 응답 예시가 있다. SDK 소스는 파트너사에 공개하지 않지만 변경 이력은 포털에서 확인할 수 있다. SDK에서 지원하지 않는 엔드포인트가 필요하면 담당 엔지니어에게 요청하고, 요청이 쌓이면 분기 로드맵에 반영한다.
