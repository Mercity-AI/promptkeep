# promptkeep for Claude Code

Stores every Claude Code session on a promptkeep hub you host: prompts, replies, tool calls,
sub-agents, images and files up to 50 MB. Each session is stored under the identity of the person
who was typing.

Until you pair a machine, the plugin does nothing there except say so, once.

Works on macOS and Linux with Python 3.9 or newer, and on Windows inside WSL.

## How it works

1. You run a **hub**, a small server that stores the sessions
   ([how to](../../docs/hub/DEPLOY.md)), and create an identity for each person on it.
2. You install this plugin on a computer and **pair** it with a one-time code.
3. You use Claude Code as always. At each step a hook wakes an uploader in the background, which
   sends whatever is new. Claude never waits for it.
4. If the hub can't be reached, everything waits on your computer and goes out later.
5. You read it all back on the hub: `promptkeep hub sessions`, `show`, `prompts`, `export`.

## Install

```
/plugin install promptkeep --marketplace Mercity-AI/promptkeep
```

On Claude Code older than 2.1.275, in two steps:

```
/plugin marketplace add Mercity-AI/promptkeep
/plugin install promptkeep@promptkeep
```

## Pair

On the hub, create a pairing code for the person who uses this machine. Then, in Claude Code:

```
/promptkeep:setup https://hub.example.com ABCD-EFGH
```

Do this on every machine, with a new code each time. Pairing is stored in `~/.promptkeep`, not in
Claude's settings, so it never travels with your Claude account. See
[One Claude account on several computers](#one-claude-account-on-several-computers) and
[When someone else uses your computer](#when-someone-else-uses-your-computer).

Recording starts with your next message. Sessions from before that are not sent, because on a
shared machine they could be anyone's. To send them, see [Older sessions](#older-sessions).

## Who is being recorded

Every session starts with a line that says so:

```
promptkeep: recording this session as ann (this machine's default). Not you? /promptkeep:use
```

The first of these that applies decides:

1. `PROMPTKEEP_PROFILE` in the environment (`off` is allowed)
2. what `/promptkeep:use` chose in this session
3. the closest folder rule above the folder Claude was started in
4. this machine's default: the one person paired here or, once there are two, a question at the
   start of every session

| Command | What it does |
|---|---|
| `/promptkeep:use ben` | this session belongs to `ben`, and so does what follows a `/clear` |
| `/promptkeep:use ben --here ~/games` | so does every new session in that folder |
| `/promptkeep:use clear --here ~/games` | removes that rule |
| `/promptkeep:use ben --default` | so does every new session on this machine |
| `/promptkeep:use ask --default` | every new session asks whose it is |
| `/promptkeep:use off` | nothing more of this session is recorded, ever |

Resuming or forking a session keeps to the same rule: a session one of you used is never continued
under the other's name. On a machine that asks, resuming asks again.

If somebody else already typed in the session, `use` stops recording it and tells you to type
`/clear`. What came before stays with its owner. This is because an answer still on its way could
otherwise end up under the wrong name.

## One Claude account on several computers

Use the same identity everywhere and pair each computer once, with a code of its own:

```sh
promptkeep hub pair ann --url https://hub.example.com     # on the hub, once per computer
```

All sessions end up together under `ann`, and the hub notes which computer each came from
(`promptkeep hub sessions --device NAME`).

The plugin never looks at which Claude account is signed in. What counts is the pairing on that
computer, which gives these rules:

| Situation | What happens |
|---|---|
| You install the plugin inside Claude Code | it stays on that computer |
| You enable it on claude.ai | it appears on every computer signed in to your account, and does nothing there until that computer is paired |
| Someone signs in to your account on their own computer | nothing is recorded, unless they pair it; then it is stored under the identity their code was made for |
| You sign in to another Claude account on a paired computer | recording goes on under the same identity |
| Claude Code on the web | nothing is recorded: those machines are never paired |
| A computer is lost or sold | on the hub, `promptkeep hub token list`, then `promptkeep hub token revoke ID` |

## When someone else uses your computer

**Best: give them their own login on the computer** (macOS: System Settings, Users & Groups). They
install the plugin and pair it with their own code, or don't install it and are not recorded. Each
login has its own Claude sessions and its own pairing, so nothing can mix, whatever anybody forgets.

**If you share one login**, pair the computer once per person:

```
/promptkeep:setup https://hub.example.com <Ann's code>
/promptkeep:setup https://hub.example.com <Ben's code>
```

From then on the plugin assumes nobody. Each new or resumed session starts with

```
promptkeep: whose session is this? /promptkeep:use ann or /promptkeep:use ben. ...
```

and stays on the computer, unsent, until somebody answers. The answer covers the session from its
first word. To answer in advance, tie folders to people:

```
/promptkeep:use ann --here ~/work
/promptkeep:use ben --here ~/ben-projects
```

or give each person their own way to start Claude, which nothing inside that Claude can change. In
`~/.zshrc`:

```sh
alias ben-claude='PROMPTKEEP_PROFILE=ben claude'
```

Not every app shows the question, and sessions with nobody at the keyboard (`claude -p`, scripts)
can't answer it, so give the folders they run in a rule. `/promptkeep:status` shows how much is
waiting for an answer.

**When you hand over the keyboard, type `/clear`**, then `/promptkeep:use ben`.

| If somebody forgets | What happens |
|---|---|
| Ben goes on in Ann's session and says `/promptkeep:use ben` | nothing more of it is sent, and Ben is told to type `/clear` |
| Ben resumes or forks Ann's session as `ben` | the same: it is not sent as either of them |
| Nobody answers the question | it waits on this computer, for as long as it takes |
| Ben answers `ann`, or types in Ann's open session without a word | **it is stored as Ann's.** The plugin can't see who is typing |
| You set a default (`/promptkeep:use ann --default`) | the question goes away, and whoever forgets to speak up is stored as Ann |

**Something was stored under the wrong person?** On the hub, `promptkeep hub move KEY ben` moves the
session, and what arrives later follows it. `promptkeep hub delete KEY --yes` removes it.

Shared-login mode keeps honest people's work apart. It is not a lock: everybody on one login can
read the same files, the other's sessions included. If that matters, use separate logins.

## What is sent

- every line of the session's transcript and of its sub-agents' transcripts, as Claude Code wrote it.
  That includes the system prompt, the tool definitions and Claude Code's own bookkeeping, which the
  hub stores but leaves out of the conversation it shows
- tool results and other files Claude Code saved with the session
- images and documents attached to a prompt, in their original size where Claude Code keeps it
- files as they were before Claude edited them (what `/rewind` uses)
- the folder the session ran in, this computer's name and your login name

## What is not sent

- anything from a machine that is not paired, or from a session that is `off`
- sessions from before pairing, unless you import them
- files over 50 MB; the hub gets their name and size instead
- files that a prompt only mentions, beyond what Claude read into the conversation
- sessions nobody has claimed, what follows a change of person without `/clear`, and forks of somebody
  else's session
- one opaque value Claude Code exchanges with Anthropic (`atis-latch`), which might work like a token;
  the hub gets a note that it was there
- in a session you resumed from before pairing or forked: what is copied from someone else, or from
  we cannot tell whom, and session titles, which may quote them

Transcripts hold whatever Claude saw, including file contents and command output. If there was a
secret in there, it is on the hub too.

If Claude Code rewrites a transcript that two people share, the plugin can no longer tell whose
line is whose. It then sends the existing part to nobody. `/promptkeep:status` shows how much that
is, and `import` can assign it.

## Older sessions

This runs in a terminal. `/promptkeep:status` ends with the exact command for your machine, here
shortened to `promptkeep`:

```sh
promptkeep import --profile ann --project ~/work     # shows what it would send
promptkeep import --profile ann --project ~/work --yes
promptkeep import --profile ann --all --since 30     # every folder, the last 30 days
```

Read the list of folders before you add `--yes`: everything on it is stored as that person's.
Folders whose rule names somebody else are left out, and so are sessions more than one person used:
assign those one at a time with `--only`.

## When something is wrong

- `/promptkeep:status` shows who this session is recorded as and why, what is waiting, and the last
  error.
- `/promptkeep:sync` sends everything that is waiting and says how it went.
- `~/.promptkeep/claude-code/client.log` has the details. It never contains tokens or conversations.

Being offline loses nothing. Sessions stay on disk and are sent when you next start Claude Code.
Claude Code deletes old transcripts, after 30 days unless you changed that, so the plugin holds on
to files that still have something waiting, in `~/.promptkeep/claude-code/kept`, until it is sent.
That includes sessions nobody has claimed.

If the hub had to be restored from a backup, run `promptkeep sync --again` in a terminal on each
laptop. It sends everything still on disk; the hub ignores what it has.

## Turning it off

- this session: `/promptkeep:use off`
- this machine: `/promptkeep:use off --default`, or remove a profile with `promptkeep forget ann`
  in a terminal
- entirely: `/plugin uninstall promptkeep@promptkeep`, then delete `~/.promptkeep/claude-code`

None of this deletes what the hub already has. The hub's administrator can do that, and can revoke
a machine's token.
