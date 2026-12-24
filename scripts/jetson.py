#!/usr/bin/env python3
"""Connect to the team's Jetson through its wired address or a hotspot."""
import argparse
import ipaddress
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import subprocess
import sys


WIRED = '192.168.100.1'
PC = '192.168.100.2'
FORWARD = '127.0.0.1:15902:127.0.0.1:5902'


def wireless_ip():
    """Resolve the advertised vehicle name without probing the subnet."""
    try:
        info = socket.getaddrinfo('huins-desktop.local', None, socket.AF_INET, socket.SOCK_STREAM)
    except socket.gaierror:
        info = []
    addresses = {ipaddress.IPv4Address(row[4][0]) for row in info}
    candidates = [ip for ip in addresses if not ip.is_loopback and str(ip) != WIRED]
    if len(candidates) != 1:
        raise SystemExit('무선 IP를 특정하지 못했습니다. 핫스팟의 연결 기기에서 IP를 확인해 직접 지정하세요.')
    return candidates[0]


def ssh_command(ip):
    """Always verify the key previously checked on the wired connection."""
    return ['ssh', f'-oHostKeyAlias={WIRED}', '-oStrictHostKeyChecking=yes',
            '-oUpdateHostKeys=no', '-oConnectTimeout=6', '-oServerAliveInterval=5',
            '-oServerAliveCountMax=2', f'huins@{ipaddress.IPv4Address(ip)}']


def output(*args):
    return subprocess.check_output(args, text=True, env={**os.environ, 'LC_ALL': 'C'})


def require_wired(device):
    routes = json.loads(output('ip', '-j', '-4', 'route', 'get', WIRED))
    if not any(r.get('dev') == device and r.get('prefsrc') == PC and 'gateway' not in r
               for r in routes):
        raise SystemExit(f'{device}에서 {PC} → {WIRED} 직결 경로가 없습니다. wired를 먼저 실행하세요.')


def wired(device):
    if not re.fullmatch(r'[\w.-]{1,15}', device) or device in ('.', '..'):
        raise SystemExit('유선 장치 이름을 확인하세요.')
    carrier = Path('/sys/class/net') / device / 'carrier'
    if carrier.read_text().strip() != '1':
        raise SystemExit(f'{device}에 랜선을 연결하고 차량 전원을 확인하세요.')
    address = PC + '/24'
    if address not in output('nmcli', '-g', 'IP4.ADDRESS', 'device', 'show', device).splitlines():
        matches = []
        for row in output('nmcli', '-t', '-f', 'UUID,NAME', 'connection', 'show').splitlines():
            uuid, _, name = row.partition(':')
            if name == 'Orin-NX':
                fields = 'connection.interface-name,ipv4.addresses,ipv4.never-default'
                profile = output('nmcli', '-g', fields, 'connection', 'show', 'uuid', uuid)
                if profile.splitlines() == [device, address, 'yes']:
                    matches.append(uuid)
        if len(matches) != 1:
            raise SystemExit(f'{device}에 맞는 Orin-NX 프로필이 {len(matches)}개입니다. 설정을 유지합니다.')
        subprocess.run(['nmcli', 'connection', 'up', 'uuid', matches[0], 'ifname', device], check=True)
    require_wired(device)
    print(f'PC 유선 경로 확인 · {PC} → {WIRED} ({device})')


# Run on the Jetson. Keep stdin on the SSH terminal for interactive nmcli prompts.
WIFI = """
import subprocess as sp
sp.run(['nmcli', 'device', 'status'], check=True)
status = sp.check_output(['nmcli', '-t', '-f', 'DEVICE,TYPE', 'device'], text=True)
devices = [row.split(':')[0] for row in status.splitlines() if row.endswith(':wifi')]
if len(devices) != 1:
    raise SystemExit('Wi-Fi 장치가 한 개여야 합니다. Jetson의 무선 어댑터를 확인하세요.')
dev = devices[0]
ssid = input('핫스팟 SSID 입력 (이미 연결했다면 Enter) > ')
if ssid:
    scan = sp.check_output(['nmcli', '-t', '-e', 'no', '-f', 'SECURITY,SSID',
                            'device', 'wifi', 'list', 'ifname', dev, '--rescan', 'yes'], text=True)
    networks = (row.partition(':') for row in scan.splitlines())
    security = [s for s, _, name in networks if name == ssid]
    if not security or not all('WPA2' in s or 'WPA3' in s for s in security):
        raise SystemExit('해당 SSID의 WPA2 또는 WPA3 보안을 확인할 수 없습니다.')
    sp.run(['nmcli', '--ask', 'device', 'wifi', 'connect', ssid, 'ifname', dev,
            'private', 'yes'], check=True)
ips = sp.check_output(['nmcli', '-g', 'IP4.ADDRESS', 'device', 'show', dev], text=True)
if not ips.strip():
    raise SystemExit('무선 IPv4가 없습니다. 핫스팟 연결과 DHCP를 확인하세요.')
for addr in ips.splitlines():
    print('Jetson Wi-Fi IPv4', dev, addr.split('/')[0])
"""


CHECK = r"""
import json, os, re, socket, subprocess, sys
addr = os.environ['SSH_CONNECTION'].split()[2]
interfaces = json.loads(subprocess.check_output(['ip', '-j', '-4', 'addr', 'show']))
dev = next((d['ifname'] for d in interfaces if any(a['local'] == addr for a in d['addr_info'])), None)
print('SSH', socket.gethostname(), addr, dev, flush=True)
if not dev or addr != sys.argv[1]:
    raise SystemExit('SSH 도착 주소와 지정한 IP가 다르거나 인터페이스를 찾을 수 없습니다.')
try:
    with socket.create_connection(('127.0.0.1', 5902), timeout=3) as conn:
        banner = conn.makefile('rb').read(12)
except OSError as error:
    raise SystemExit(f'VNC 응답 확인 실패 · {error}')
if not re.fullmatch(rb'RFB \d{3}\.\d{3}\n', banner):
    raise SystemExit('5902 포트에서 VNC RFB 응답이 없습니다.')
print('VNC 127.0.0.1:5902', banner.decode('ascii').strip())
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action, help_text in [('wired', 'PC 유선 경로 준비'), ('wifi', '유선 SSH로 Jetson 핫스팟 연결')]:
        commands.add_parser(action, help=help_text).add_argument('--device', default='enp12s0')
    commands.add_parser('find', help='huins-desktop.local의 무선 IP 찾기')
    for action, help_text in [('check', 'SSH·VNC 응답 확인'), ('ssh', 'SSH 셸과 VNC 터널 열기')]:
        commands.add_parser(action, help=help_text).add_argument('ip', nargs='?', type=ipaddress.IPv4Address)
    commands.add_parser('vnc', help='터널로 TigerVNC Viewer 접속')
    args = parser.parse_args(argv)
    if args.action == 'find':
        return print(wireless_ip())
    if args.action in ('check', 'ssh') and args.ip is None:
        args.ip = wireless_ip()
    if args.action == 'wired':
        return wired(args.device)
    if args.action == 'wifi':
        require_wired(args.device)
        cmd = ssh_command(WIRED)
        cmd[1:1] = ['-t', '-b', PC]
        cmd.append(shlex.join(['python3', '-c', WIFI]))
    elif args.action == 'check':
        cmd = ssh_command(args.ip) + [shlex.join(['python3', '-c', CHECK, str(args.ip)])]
    elif args.action == 'ssh':
        cmd = ssh_command(args.ip)
        cmd[1:1] = ['-oExitOnForwardFailure=yes', '-L', FORWARD]
    else:
        cmd = [shutil.which('xtigervncviewer') or 'vncviewer', '127.0.0.1::15902']
    return subprocess.run(cmd).returncode


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit(130)
