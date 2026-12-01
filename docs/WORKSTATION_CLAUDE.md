# Using the Claude app on the university workstation

Short guide for Nouran, Ganna, Kareem and Sheghaf. The Claude desktop app (Code tab) can run Claude Code
directly on the workstation over SSH, so Claude works where the data, the image and Slurm are.
Workstation background (image, `~/bin/fqml`, Slurm, speeds): `CONTEXT.md` section 3.

**The one thing to remember:** the four of us share **one** Linux account (`sheghaf.320230169`, login node
`csit-csc`). Every file, every job and every login on that account is visible to the others, and the
16-thread limit is shared by all of us.

## 1. Add an SSH key

1. On the laptop, make a key once (skip if one exists):
   `ssh-keygen -t ed25519 -C "<your E-JUST email>"`
   The comment (`-C`) puts the owner's name on the key, so the team can tell the keys apart.
2. Send **only the public key** (`~/.ssh/id_ed25519.pub`) to a member who already has access. They append it
   as one line to `~/.ssh/authorized_keys` on the workstation. Never send or copy the private key (the file
   without `.pub`).
3. Check from the laptop: `ssh sheghaf.320230169@<workstation address> hostname` should print `csit-csc`.
   The workstation address is not written in the repo; ask Kareem (who set the workstation up).

## 2. Create the SSH environment in the Claude app

In the Claude desktop app, open the Code tab, open the environment picker and add an SSH connection
(menu names can differ between app versions):

- host: the workstation address from step 1, user: `sheghaf.320230169`
- key: the private key from step 1 (`~/.ssh/id_ed25519`)
- folder: the member's own working folder from step 3, never `~` itself

Start every session in that folder.

## 3. A working folder of one's own

Each member works in their own clone, named after them, for example `~/FQML-NIDS-ganna`:

```bash
git clone https://github.com/Nouran24625/FQML-NIDS.git ~/FQML-NIDS-ganna
cd ~/FQML-NIDS-ganna
git config --local user.name "<GitHub user name>"
git config --local user.email "<email used on GitHub>"
export FQML_REPO=$HOME/FQML-NIDS-ganna      # ~/bin/fqml runs the code of this clone
```

- Set `user.name` and `user.email` with `--local` (this clone only). The global git config is shared by all
  four of us, so it stays empty.
- Never edit, pull or reset another member's folder. `~/FQML-NIDS` is Kareem's: his federated grid runs from it.
- The cleaned parquet is not in git. `~/bin/fqml` binds the checked copy on each node's local disk into the
  clone automatically.

## 4. The shared rules: `~/.claude/CLAUDE.md`

Claude reads `~/.claude/CLAUDE.md` at the start of **every** session on this account, whoever starts it,
together with the repo's own `CLAUDE.md`. It holds the workstation rules: work only in one's own clone,
run code through `~/bin/fqml`, send anything heavier than a quick test through `sbatch`, cancel only jobs
from one's own session, push only one's own branch and never to `main`, and keep stand-in results in
`results/e0_standin` without reporting them. Read it once before the first session. It is shared, so any
change to it is agreed with the team first.

## 5. The 16-thread limit

The `student` QOS allows **16 CPU threads per user**, and all four of us are that one user. A task asks for
at least 2 threads.

- Before submitting, check what is running: `squeue -u $USER`.
- Run experiments as job arrays and cap them with `%` (for example `--array=0-22%4` with 2 threads per task
  uses 8 threads). Lower the cap while someone else's array is running; the rules file says by how much.
- Jobs over the limit are not refused. They wait (`QOSMaxCpuPerUserLimit`) and hold up everyone's queue.
- Cancel only jobs started in one's own session. To pause someone else's array, ask them.

## 6. GitHub login in a separate folder

A plain `gh auth login` would store the token in `~/.config/gh`, and every session on the shared account
would then act as that person on GitHub. Each member therefore logs in into a folder of their own and
connects only their own clone to it.

1. Install `gh` once, without sudo, into `~/.local/bin` (it is already there; `gh --version` checks).
2. Make a **fine-grained** token on GitHub, limited to `Nouran24625/FQML-NIDS`, with Contents and Pull
   requests set to read and write, and a short expiry.
3. Log in from the app's terminal (the token is typed in, never pasted into a chat with Claude):

   ```bash
   GH_CONFIG_DIR=$HOME/.config/gh-ganna gh auth login --hostname github.com --git-protocol https --with-token < /dev/tty
   ```

   Paste the token, press Enter, then Ctrl-D. Check with `GH_CONFIG_DIR=$HOME/.config/gh-ganna gh auth status`.
4. Let git in the member's own clone push through that login (this clone only, not the global config):

   ```bash
   cd ~/FQML-NIDS-ganna
   git config --local credential.https://github.com.helper ''
   git config --local --add credential.https://github.com.helper "!GH_CONFIG_DIR=$HOME/.config/gh-ganna $HOME/.local/bin/gh auth git-credential"
   ```

5. Other `gh` commands need the same prefix, for example `GH_CONFIG_DIR=$HOME/.config/gh-ganna gh pr list`.

The token is stored in plain text in `~/.config/gh-<name>/hosts.yml` (there is no keyring on the
workstation), and the others on the account can read it. That is why the token is limited to one repository
and expires soon. Never commit it, print it or give it to Claude.
