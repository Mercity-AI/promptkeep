# Running a hub

The hub is one process and one directory: `hub.db` (SQLite) and `blobs/` (images and files). Every
command below works on that directory, given as `--data DIR` or `PROMPTKEEP_HUB_DATA`.

> **What you are about to store.** A transcript holds whatever Claude read or printed: source
> code, `.env` files, API keys, customer data, private messages. The hub keeps all of it, in
> clear text. Treat its disk, its backups and its admin tokens like a password store: an
> encrypted disk, encrypted backups, few people with a login on the host, and never plain HTTP
> across a network you don't control.

## 1. Start it

**With uv**, from a checkout:

```bash
uv tool install '.[hub]'
export PROMPTKEEP_HUB_DATA=/var/lib/promptkeep
promptkeep hub serve                      # http://127.0.0.1:8421
```

As a systemd service (`/etc/systemd/system/promptkeep-hub.service`):

```ini
[Service]
User=promptkeep
StateDirectory=promptkeep
StateDirectoryMode=0700
Environment=PROMPTKEEP_HUB_DATA=/var/lib/promptkeep
ExecStart=/usr/local/bin/promptkeep hub serve
Restart=always

[Install]
WantedBy=multi-user.target
```

(`UV_TOOL_BIN_DIR=/usr/local/bin UV_TOOL_DIR=/opt/uv-tools` puts the install where a service
account can run it.) Run the other commands as that user too, so the files stay its own:
`sudo -u promptkeep PROMPTKEEP_HUB_DATA=/var/lib/promptkeep promptkeep hub ...`.

**With Docker**:

```bash
docker build -t promptkeep-hub .
docker run -d --name hub --restart unless-stopped \
  -p 127.0.0.1:8421:8421 -v promptkeep-hub:/data promptkeep-hub
```

Run commands with `docker exec hub promptkeep hub ...`. If you mount a host directory instead of a
named volume, give it to the container's user first: `chown 10001 DIR`.

Run one hub per directory, and keep the directory on a local disk: SQLite's locking is not
reliable on network file systems.

## 2. Put encryption in front

The hub speaks plain HTTP and listens on localhost. Something else has to carry it to your laptops.

**On the internet**, a reverse proxy with a certificate. With Caddy this is the whole Caddyfile:

```
hub.example.com {
    reverse_proxy 127.0.0.1:8421
}
```

With nginx, also set `client_max_body_size 145m`; its default of 1 MB rejects most uploads. Don't put
a login page (Cloudflare Access and the like) in front of it: the plugin can't log in, and keeps
everything until it is gone.

Give the hub 2 GB of memory. It normally needs a fraction of that, but a pasted 50 MB file takes
about 600 MB while it is being stored, and two may arrive at once.

**Privately**, Tailscale, which is the better choice if only your own machines need it:

```bash
tailscale serve --bg 8421                 # https://<machine>.<tailnet>.ts.net
```

The hub ignores `X-Forwarded-*` headers unless told whom to believe
(`promptkeep hub serve --trusted-proxy 127.0.0.1`).

## 3. Connect a machine

An identity is a person whose work is kept apart. Make one per person, then one pairing code per
person per machine:

```bash
promptkeep hub identity add ann --name Ann
promptkeep hub identity add ben
promptkeep hub pair ann --url https://hub.example.com
```

`pair` prints the line to type in Claude Code on that machine, where the plugin has to be
installed first:

```
/plugin marketplace add Mercity-AI/promptkeep
/plugin install promptkeep@promptkeep
/promptkeep:setup https://hub.example.com ABCD-EFGH
```

A code works once, for 15 minutes. A machine that was never paired sends nothing.

Someone with two laptops gets two codes for one identity. Two people on one laptop get a code each;
read [When someone else uses your computer](../../plugins/claude-code/README.md#when-someone-else-uses-your-computer)
first, since separate logins on the laptop are the safer way.

## 4. Read, and fix mistakes

```bash
promptkeep hub sessions --identity ann --q deploy
promptkeep hub show KEY --tools
promptkeep hub prompts --since 2026-01-01 --full
promptkeep hub export KEY --raw -o session.jsonl      # the transcript, byte for byte
promptkeep hub export KEY --raw --every               # and what Claude Code later rewrote in it
promptkeep hub move KEY ben                           # stored under the wrong person
promptkeep hub delete KEY --yes
```

A move also redirects what the laptop sends later. A delete removes what has arrived so far: if
that session is still going, its next lines start it again.

To read over HTTP, make a token. Prefer `read`, which sees one identity, to `admin`, which sees
and deletes everything. A token is shown once.

```bash
promptkeep hub token create --scope read --identity ann
promptkeep hub token list
promptkeep hub token revoke 3                         # a lost laptop, a leaked token
```

## 5. Back it up

```bash
promptkeep hub backup /backup/promptkeep          # while it runs; daily, from cron
promptkeep hub verify --data /backup/promptkeep   # is all of it there, and intact?
```

A backup is a hub: to restore, copy it to an empty directory and serve that. Uploads wait while the
database is copied and are never lost, and a second backup to the same place only copies new files.
Never copy `hub.db` with `cp` while the hub runs: recent writes are in `hub.db-wal`.

In Docker, back up to a second mounted directory (`-v /backup:/backup`, given to uid 10001).

Laptops don't notice that a hub went back in time. After a restore, run `promptkeep sync --again` on
each (see the plugin's README). It brings back what they still have on disk.

Try a restore once before you rely on it, and watch the disk: a full one stops uploads, though the
laptops keep what they could not send.

## 6. Update

Back up, install the new version, restart. Laptops keep what they could not send and catch up
afterwards. A hub refuses a database written by a newer version, so going back means restoring
the backup.

Sessions, prompts and messages are derived from the stored lines. When a release reads
transcripts better, apply it to what is already there:

```bash
promptkeep hub reindex
```
