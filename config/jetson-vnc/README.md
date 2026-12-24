# 핫스팟으로 Jetson에 다시 연결하기

[Notion 무선연결 가이드](https://app.notion.com/p/440243d742fa8037820bea96e8a79f36)에 최초 설치, IP 찾기, PC 교체와 연결 오류 해결 방법이 있다. 차량과 PC를 같은 휴대폰 핫스팟에 연결한다.

## 이미 설정한 PC와 차량

이 PC의 터미널에서 저장소 최상위로 이동해 실행한다. SSH는 기존 유선 주소 `192.168.100.1`로 등록된 차량의 호스트 키를 대조한다. 새 PC에서는 가이드 4️⃣에서 먼저 해당 차량의 지문을 확인한다.

```text
conda activate mujoco
python -m scripts.jetson find
python -m scripts.jetson ssh
```

SSH 터미널을 열어 둔다. TigerVNC Viewer에서 **`127.0.0.1::15902`**로 접속한다. 또는 같은 환경의 새 PC 터미널에서 `python -m scripts.jetson vnc`를 실행한다. 연결이 끊기면 IP부터 다시 확인한다. 종료할 때는 Viewer를 닫고 SSH에서 `exit`를 입력한다.

- `find`는 `huins-desktop.local`을 조회한다. 검색이 안 되면 휴대폰의 연결 기기 또는 Jetson에서 `ip -br -4 addr`로 확인한 무선 IPv4를 `ssh` 명령 뒤에 붙인다.
- `python -m scripts.jetson check`는 SSH 도착 주소와 VNC 서버의 응답을 확인한다. 로그인과 화면 수신은 Viewer에서 별도로 확인한다.
- 랜선으로 초기 연결할 때는 `python -m scripts.jetson wired`가 PC의 기존 `Orin-NX` 프로필 중 `enp12s0` 및 `192.168.100.2/24`에 맞는 프로필을 활성화한다. 장치가 다르면 `--device 장치명`을 붙인다. `wifi`는 유선 SSH에서 무선 접속을 시도한다. 권한을 요구하면 기존 유선 Viewer에서 Jetson의 Wi-Fi 메뉴를 사용한다.

## Jetson의 VNC 연결 경로

지급 차량의 `jetson-vnc.service`와 `~/.vnc/jetson-ubuntu-session`을 사용한다. 이 폴더의 서비스 설정 세 파일은 Jetson의 `~/.config/systemd/user/` 아래에 같은 구조로 둔다.

| 연결 | Jetson에서 받는 주소 |
|---|---|
| PC의 SSH 터널 `127.0.0.1:15902` | `127.0.0.1:5902` |
| 유선 직결 | `192.168.100.1:5902` |

두 주소는 [소켓](hy-navi-vnc-wired.socket)이 받고 [전달 서비스](hy-navi-vnc-wired.service)가 TigerVNC의 `127.0.0.1:5912`로 연결한다. [서버 설정](jetson-vnc.service.d/hy-navi.conf)은 화면 번호 `:2`와 TLSVnc 인증을 유지한다. 이전 서버가 5902를 사용 중이면 새 소켓과 포트가 충돌한다. 설정을 바꿀 때는 유선 SSH를 유지한 채 이전 서버를 먼저 종료하고 세 파일을 함께 적용한다.

변경 후에는 유선과 무선에서 각각 화면이 열리는지, 재부팅 후에도 연결되는지 확인한다. `check`로는 서버 응답까지 확인할 수 있다.

### 원상 복구

VNC가 재시작되므로 작업을 저장하고 유선 SSH로 접속한다. 사용자 서비스에서 `hy-navi-vnc-wired.socket`의 자동 시작을 해제하고 소켓과 전달 서비스를 중지한다. 위 세 파일만 별도 폴더로 옮겨 보관한다. 이후 `systemctl --user daemon-reload`와 `systemctl --user restart jetson-vnc.service`를 순서대로 실행해 원래 유선 연결을 확인한다.
