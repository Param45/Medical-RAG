#!/bin/sh
# Backend container entrypoint. The GraphRAG image first starts its bundled Neo4j
# (bolt://localhost:7687, reachable only inside the container), then the API. One instance
# holds every patient, kept apart by patient-keyed ids and patient-filtered queries.
set -e

start_neo4j() {  # $1 instance name, $2 password, $3 bolt port, $4 http port
    home="/opt/neo4j-$1"
    if [ -z "$2" ]; then
        echo "Neo4j '$1' has no password: /opt/neo4j-passwords is empty or unreadable." >&2
        exit 1
    fi
    if [ ! -d "$home/conf" ]; then
        mkdir -p "$home"
        cp -r "$NEO4J_HOME/conf" "$home/conf"
        # Drop any defaults for the keys set below; Neo4j rejects a setting declared twice.
        sed -i -E '/^(server\.default_listen_address|server\.(bolt|http)\.listen_address|server\.https\.enabled|server\.directories\.(data|logs|run)|server\.memory\.(heap\.initial_size|heap\.max_size|pagecache\.size))=/d' "$home/conf/neo4j.conf"
        cat >> "$home/conf/neo4j.conf" <<EOF
server.default_listen_address=127.0.0.1
server.bolt.listen_address=:$3
server.http.listen_address=:$4
server.https.enabled=false
server.directories.data=$home/data
server.directories.logs=$home/logs
server.directories.run=$home/run
server.memory.heap.initial_size=256m
server.memory.heap.max_size=512m
server.memory.pagecache.size=256m
EOF
    fi
    export NEO4J_CONF="$home/conf"
    # Sets the password on a fresh data directory; a restarted container already has one.
    neo4j-admin dbms set-initial-password "$2" || true
    neo4j start
    tries=0
    until curl -sf "http://127.0.0.1:$4" >/dev/null; do
        tries=$((tries + 1))
        if [ "$tries" -ge 120 ]; then
            echo "Neo4j '$1' did not come up within 120s:" >&2
            tail -n 50 "$home/logs/neo4j.log" >&2 || true
            exit 1
        fi
        sleep 1
    done
    echo "Neo4j '$1' ready on bolt port $3"
}

if [ "$RAG_ENGINE" = "graph" ]; then
    # It listens on 127.0.0.1 inside this container only, so its password needs no
    # configuration: a random one is made on first start and kept in a file, because a restarted
    # container keeps its database, which still expects the first password. NEO4J_PASSWORD,
    # when set, overrides it on a fresh container.
    pw_file=/opt/neo4j-passwords
    if [ ! -f "$pw_file" ]; then
        (umask 077 && python -c "import secrets; print(secrets.token_hex(16))" > "$pw_file")
    fi
    NEO4J_PASSWORD=${NEO4J_PASSWORD:-$(sed -n 1p "$pw_file")}
    export NEO4J_PASSWORD  # the API reads it to connect
    start_neo4j persistent "$NEO4J_PASSWORD" 7687 7474
fi

exec uvicorn api.main:app --host 0.0.0.0 --port "${PORT:-8000}"
