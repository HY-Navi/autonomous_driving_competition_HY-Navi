# 장치 작동 확인

## VNC에서 카메라와 라이다 함께 보기

TigerVNC Viewer에서 `192.168.100.1::5902`에 접속한다. PC 터미널에서 아래 한 줄을 실행한다.

```bash
ssh -t huins@192.168.100.1 '~/hy-navi-tools/checks/check_vehicle.sh view'
```

이미 SSH에 접속했다면 Jetson 터미널에서 `~/hy-navi-tools/checks/check_vehicle.sh view`만 실행한다.

- VNC 화면 왼쪽에는 카메라 영상, 오른쪽에는 차량 위에서 내려다본 라이다 점들이 표시된다. 위가 정면이고 원 간격은 1 m다. `Front`는 전방 ±18° 안의 최근접 거리다.
- 센서 입력이 1초 넘게 끊기면 해당 화면에 `Waiting`이 표시된다. 센서가 다시 들어오면 자동으로 갱신한다.
- VNC 창에서 `q` 또는 `Esc`를 누르거나 SSH 터미널에서 `Ctrl+C`를 누르면 창과 센서가 함께 종료된다. 개별 센서 점검은 실시간 보기를 종료한 뒤 실행한다.

## 터미널에서 수신률 확인

PC에서 SSH로 접속한 뒤 Jetson에서 나머지 명령을 차례로 실행한다.

```bash
ssh huins@192.168.100.1
cd ~/hy-navi-tools/checks
./check_vehicle.sh devices
./check_vehicle.sh camera
./check_vehicle.sh lidar
```

카메라에서 해상도·색 형식·수신률을 확인한다. 영상 자체는 VNC에서 제공 카메라 뷰어로 보고 좌우 방향과 차선이 구분되는지 확인한다. 라이다가 동작할 때 센서 높이에서 평평한 판을 정면 0.5 m, 1 m에 차례로 둔다. 터미널의 전방 최근접 거리가 판을 따라 바뀌는지 확인한다. 센서 명령은 각각 약 12초 뒤 종료하며 모터 노드를 실행하지 않는다.

## 바퀴

정지 상태에서 `./check_vehicle.sh neutral`로 Arduino 연결을 확인한다. 응답 없음 메시지만으로 바퀴 작동 여부를 판단할 수 없다.

다른 차량 제어 프로그램을 종료한다. 승인된 방법으로 차량을 고정하고 구동륜을 띄운 상태에서 현장의 구동 차단 수단을 준비한다. 한 번에 아래 명령 하나씩 실행하고 방향과 정지를 눈으로 확인한다.

```bash
./check_vehicle.sh wheel left --confirmed
./check_vehicle.sh wheel right --confirmed
./check_vehicle.sh wheel forward --confirmed
```

Arduino 준비 후 1초간 중립을 보내고 선택한 동작을 2초간 유지한다. 좌우는 속도 중립에서 조향값 80 또는 100을 보내고 전진은 조향 중립에서 속도값 98을 보낸다. 정상 종료와 Ctrl+C 처리에서 0.5초간 중립 신호를 보낸다. 시리얼이 끊기면 중립 신호를 전달할 수 없으므로 현장에서 구동을 차단한다. 점검 결과는 [실차 점검표](../../docs/01-first-drive.md)에 따라 남긴다.

[첫 화면](../../README.md) · [디버깅](../debug/README.md)
