#!/bin/sh
set -eu
test "${EULA_ACCEPTED:-false}" = true || { echo 'Owner EULA acceptance required' >&2; exit 2; }
test -s /server/server.jar
test -s /data/server.properties
case "${SERVER_SHA256:-}" in *[!a-f0-9]*|'') echo 'Valid server checksum required' >&2; exit 2;; esac
test "${#SERVER_SHA256}" = 64
printf '%s  /server/server.jar\n' "$SERVER_SHA256" | sha256sum -c -
printf 'eula=true\n' > /data/eula.txt
exec java -Xms512M -Xmx2G -jar /server/server.jar nogui
