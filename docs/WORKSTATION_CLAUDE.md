# Using the Claude app on the university workstation

Short guide for Nouran, Ganna, Kareem and Sheghaf. The Claude desktop app (Code tab) can run Claude Code
directly on the workstation over SSH, so Claude works where the data, the image and Slurm are.
Workstation background (image, `~/bin/fqml`, Slurm, speeds): `CONTEXT.md` section 3.

**The one thing to remember:** the four of us share **one** Linux account (the team's workstation account,
`<account>` below; Kareem gives its name with the Tailscale invitation, as it is not written in this public
repo). The login node is `csit-csc`; jobs run on the compute nodes, `csit-csc` and `csit-aid`. Every file, every job and every login on that account is visible to the others, and the
16-thread limit is shared by all of us.

## 0. Before starting: join the Tailscale network

The workstation is reached through the team's Tailscale network. Install Tailscale on the laptop, ask
Kareem for an invitation, and stay connected to that network whenever the workstation is used. The
workstation's address on that network and the account name are not written in the repo; Kareem gives them
out with the invitation.

Since the 6 Dec restart, Tailscale on the workstation is restarted by a watchdog that checks it every
5 minutes (it replaced the cron `@reboot` line, which ran before `/pool` was mounted and so left Tailscale
down after a reboot). If the workstation does not answer, wait 5 minutes and try again before asking Kareem.

## 1. Add an SSH key

1. On the laptop, make a key once (skip if one exists):
   `ssh-keygen -t ed25519 -C "<your E-JUST email>"`
   The comment (`-C`) puts the owner's name on the key, so the team can tell the keys apart.
2. Send **only the public key** (`~/.ssh/id_ed25519.pub`) to a member who already has access. They append it
   as one line to `~/.ssh/authorized_keys` on the workstation. Never send or copy the private key (the file
   without `.pub`).
3. Check from the laptop, connected to Tailscale: `ssh <account>@<workstation address> hostname`
   should print `csit-csc`, the login node. This only checks the connection: a job's log names the node the
   job ran on (`csit-csc` or `csit-aid`). The account name and address is the one Kareem gave with the Tailscale invitation (section 0).

## 2. Create the SSH environment in the Claude app

In the Claude desktop app:

1. Open the **Code** tab.
2. Click the **environment selector** under the prompt box, then **New environment**.
3. Open the **SSH** tab. Under **Host**, click **Add SSH connection…**
4. Enter the SSH host, `<account>@<workstation address>` (both from section 0), and click
   **Add SSH connection**.
5. Choose the folder: the member's own working folder from section 3, never `~` itself.
6. Click **Create environment**.
7. On the first connection the app shows the workstation's host key fingerprint. Accept it.

Start every session in that folder. The working folder has to exist before step 5, so the clone in
section 3 is made first, from a plain `ssh` session.

## 3. A working folder of one's own

Each member works in their own clone, named after them, for example `~/FQML-NIDS-ganna`:

```bash
git clone https://github.com/Nouran24625/FQML-NIDS.git ~/FQML-NIDS-ganna
cd ~/FQML-NIDS-ganna
git config --local user.name "<GitHub user name>"
git config --local user.email "<email used on GitHub>"
export FQML_REPO=$HOME/FQML-NIDS-ganna      # required: ~/bin/fqml runs the code of this clone, and refuses without it
mkdir -p data/interim/ciciot2023_v1
ln ~/FQML-NIDS/data/interim/ciciot2023_v1/ciciot2023_clean_v1.parquet data/interim/ciciot2023_v1/
```

- Set `user.name` and `user.email` with `--local` (this clone only). The global git config is shared by all
  four of us, so it stays empty.
- `FQML_REPO` is required in every shell that runs `~/bin/fqml` or `sbatch`. Without it `fqml` prints "set
  FQML_REPO to the clone you mean" and exits, and the `scripts/workstation/*.sbatch` jobs stop at once. It has no
  default, so code never runs in another member's clone by accident. Put the `export` in the member's own
  shell (not `~/.bashrc`, which all four of us share), or write it before the command:
  `FQML_REPO=$PWD sbatch ...`.
- The cleaned parquet is not in git, so a new clone has no data. `~/bin/fqml` checks that the clone holds
  `data/interim/ciciot2023_v1/ciciot2023_clean_v1.parquet` before it stages or binds anything; without it the
  code in the image sees no dataset. The `ln` above makes a hard link (not `ln -s`): the same file, without a
  second 1.5 GB copy. `fqml` then checks it against `data/checksums.json` and stages it to the node's local
  disk as usual. `cp` works too.
- Never edit, pull or reset another member's folder.
- Never edit, pull or reset `~/FQML-NIDS` either. It is Kareem's clone, and it holds the dataset file that every
  other clone hard-links to (or copies from). Before #71 it was also `~/bin/fqml`'s fallback when `FQML_REPO`
  was not set, which caused three silent failures; since #71 there is no fallback. (Kareem's federated grid
  runs from `/pool/scratch/<account>/kareem-fed`, not from it.)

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
- To see how far an array has got: `sacct -X -j <job>`.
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
workstation), and anyone on the account can read it, including any Claude session started there. Keeping it away
from Claude cannot be enforced on a shared account; what protects the team is the token itself: fine-grained,
limited to this one repository, and short-lived. Never commit it or print it.

## 7. When the workstation is down

The cloud Claude Code environment (Default) on this repository does not need the workstation. It can still
write code, run the tests that need no real data, and open PRs. Jobs (Slurm, `~/bin/fqml`) and anything that
reads the real data need the workstation, so they wait until it is back.
