#!/usr/bin/env bash
# ssd-latency.sh show|on|off|keep|unkeep : SSD latency settings of the machine. One expert arrives in 0.82 ms instead of 0.90,
# replies run 1-2% faster. Changes system settings, so run it with sudo.
#   on      now, until the next reboot: interrupt coalescing off, PCIe power saving off, I/O statistics off
#   off     back to the stock values now
#   keep    on, and again at every boot (a root-owned copy in /usr/local/sbin and the service ds41-ssd)
#   unkeep  removes what keep installed and goes back to stock
set -euo pipefail; [ "$EUID" = 0 ] || { echo "run with sudo"; exit 1; }
A=/sys/module/pcie_aspm/parameters/policy; Q=/sys/block/nvme0n1/queue/iostats; N=/usr/bin/nvidia-nvme-interrupt-coalescing.sh; U=nvidia-nvme-interrupt-coalescing.service; B=/usr/local/sbin/ds41-ssd; S=/etc/systemd/system/ds41-ssd.service
show() { c=$(nvme get-feature /dev/nvme0 -f 8 | awk -F: '{print $NF}'); p=$(grep -o '\[.*\]' $A); i=$(cat $Q)
  echo "coalescing $c, PCIe policy $p, I/O statistics $i"; case "$c$p$i" in *00000000\[performance\]0) echo "=> fast settings are ON";; *) echo "=> fast settings are not (all) on";; esac
  echo "=> at boot: $(systemctl is-enabled ds41-ssd.service 2>/dev/null | grep -q enabled && echo 'fast settings (kept)' || echo 'stock settings')"; }
on() { $N disable || true; echo performance > $A || echo "PCIe policy can't be changed here"; echo 0 > $Q; }
off() { $N enable || true; echo default > $A || true; echo 1 > $Q; }
case "${1:-show}" in
show) show;;
on) on; show;;
off) off; show;;
boot) on;;   # called by the service
keep) install -o root -g root -m 755 "$0" $B
  printf '[Unit]\nDescription=SSD latency settings for the DeepSeek engine\nAfter=%s\n[Service]\nType=oneshot\nExecStart=%s boot\nRemainAfterExit=yes\n[Install]\nWantedBy=multi-user.target\n' $U $B > $S
  systemctl daemon-reload; systemctl enable ds41-ssd.service; systemctl start ds41-ssd.service; show;;
unkeep) systemctl disable ds41-ssd.service 2>/dev/null || true; rm -f $S $B; systemctl daemon-reload; systemctl enable $U; off; show;;
*) echo "usage: sudo $0 show|on|off|keep|unkeep"; exit 2;;
esac
