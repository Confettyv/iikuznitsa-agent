#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
REV=$(git rev-parse --short HEAD)
git archive HEAD | ssh mvm "set -e
id kuznitsa >/dev/null 2>&1 || useradd -r -s /usr/sbin/nologin -d /opt/kuznitsa kuznitsa
if ss -ltn | grep -q ':8102 ' && ! systemctl is-active -q kuznitsa; then echo 'порт 8102 занят другой службой'; exit 1; fi
rm -rf /opt/kuznitsa.new && mkdir -p /opt/kuznitsa.new && tar -x -C /opt/kuznitsa.new
echo $REV > /opt/kuznitsa.new/REVISION
rm -rf /opt/kuznitsa.old; [ -d /opt/kuznitsa ] && mv /opt/kuznitsa /opt/kuznitsa.old; mv /opt/kuznitsa.new /opt/kuznitsa
if [ ! -f /etc/kuznitsa.env ]; then install -m 640 -g kuznitsa /opt/kuznitsa/.env.example /etc/kuznitsa.env; echo 'создан /etc/kuznitsa.env из .env.example: впиши ключи'; fi
install -m 644 /opt/kuznitsa/deploy/kuznitsa.service /etc/systemd/system/kuznitsa.service
[ -f /etc/nginx/sites-available/kuznitsa ] || install -m 644 /opt/kuznitsa/deploy/kuznitsa.nginx /etc/nginx/sites-available/kuznitsa
ln -sf /etc/nginx/sites-available/kuznitsa /etc/nginx/sites-enabled/kuznitsa
systemctl daemon-reload && systemctl enable -q kuznitsa && systemctl restart kuznitsa
nginx -t 2>/dev/null && systemctl reload nginx
if [ ! -d /etc/letsencrypt/live/kuznitsa.paira.ru ]; then
  getent hosts kuznitsa.paira.ru >/dev/null || { echo 'нет DNS-записи kuznitsa.paira.ru: заведи A-запись и выложи снова'; exit 1; }
  certbot --nginx -d kuznitsa.paira.ru -n --redirect -q
fi
sleep 2; systemctl is-active kuznitsa
curl -fsS -m 5 -o /dev/null -w 'health %{http_code}\n' http://127.0.0.1:8102/health
systemctl show kuznitsa -p MemoryCurrent"
echo "выложен $REV на https://kuznitsa.paira.ru"
