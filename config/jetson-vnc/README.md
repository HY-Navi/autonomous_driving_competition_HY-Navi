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

## 해당 차량에 적용한 설정

Jetson의 `~/.config/systemd/user/` 아래에 이 폴더의 서비스 설정 세 파일을 같은 구조로 배치했다. 원본 `jetson-vnc.service`가 유선 IP에만 연결돼 있던 지급 차량용이다. [추가 설정](jetson-vnc.service.d/hy-navi.conf)은 TigerVNC의 `:2` 화면과 TLSVnc 인증을 유지하고 내부 주소에서 수신한다. SSH 터널이 PC의 `127.0.0.1:15902`를 Jetson의 `127.0.0.1:5902`로 연결한다. 기존 유선 접속은 [소켓](hy-navi-vnc-wired.socket)과 [전달 서비스](hy-navi-vnc-wired.service)가 맡는다.

이 차량에서 랜선을 분리한 상태로 SSH와 VNC 화면을 확인했다. 설정 변경 후 유선 직결 재시험과 전원 재부팅 시험은 남아 있다.

### 원상 복구가 필요할 때만

VNC가 재시작되므로 작업을 저장하고 **유선 SSH에서** 실행한다. 세 파일을 별도 폴더로 옮기고 원본 서비스를 다시 불러온다. 무선 VNC 터널은 이 시점부터 사용할 수 없다.

```bash
(
set -eu
cd "$HOME/.config/systemd/user"
backup=$(mktemp -d "$HOME/hy-navi-vnc-backup.XXXXXXXX")
echo "$backup"
systemctl --user disable --now hy-navi-vnc-wired.socket
systemctl --user stop hy-navi-vnc-wired.service
mv jetson-vnc.service.d/hy-navi.conf hy-navi-vnc-wired.socket hy-navi-vnc-wired.service "$backup/"
systemctl --user daemon-reload
systemctl --user restart jetson-vnc.service
)
```
