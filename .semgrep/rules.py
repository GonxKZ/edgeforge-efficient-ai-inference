"""Examples for `semgrep scan --test`. Nobody runs this file: each comment says what the next line has to give."""

# ruleid: no-pickle
import pickle
import subprocess

# ruleid: declared-downloads
import urllib.request

import numpy as np
import torch

# ruleid: weights-only
torch.load("weights.pt")
# ruleid: weights-only
torch.load("weights.pt", weights_only=False)
# ok: weights-only
torch.load("weights.pt", map_location="cpu", weights_only=True)

# ruleid: no-pickle
np.load("answers.npz", allow_pickle=True)
# ok: no-pickle
np.load("answers.npz", allow_pickle=False)

# ruleid: no-shell
subprocess.run("ls *", shell=True)
# ok: no-shell
subprocess.run(("ls", "."))

# ruleid: no-remote-code
AutoModel.from_pretrained("somebody/model", trust_remote_code=True)
# ruleid: no-remote-code
torch.hub.load("somebody/repository", "model")
# ok: no-remote-code
AutoModel.from_pretrained("somebody/model")

# ruleid: declared-downloads
torch.hub.load_state_dict_from_url("https://example.org/weights.pt")
