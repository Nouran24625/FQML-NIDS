# Formal proof of the channel (E7), part 1

`channel.pv` is the handshake of `fqml/pq/channel.py`, plus one global model and one update, written for the prover
ProVerif 2.05. ProVerif looks at every possible behaviour of an attacker on the network, for any number of sites and
sessions, and either proves a property or shows an attack. Results: `results/e7/proof.md`.

```bash
docker build -t fqml-proverif formal                                  # once; the prover has its own small image
docker run --rm -v "$PWD":/workspace --user "$(id -u):$(id -g)" fqml-proverif python3 formal/prove.py
```

## What part 1 shows

1. **The keys and the models stay secret** from everyone except the server and the honest sites of the run.
2. **Each side knows who the other side is.** When one side accepts, the other side took part in the same handshake, with
   the same keys, and only once. This holds also when the attacker owns sites that the server trusts, and when such a
   site is registered with the public key of an honest one.
3. **A model that is accepted was sent by the other side in this session**, and only once.
4. **Weakened copies are caught.** Five copies each lose one protection, and ProVerif finds the attack every time. Without
   this, a mistake in the model could make the proof succeed for the wrong reason.

## What it assumes

- The cryptography is perfect: ML-KEM, X25519, ML-DSA, HKDF, HMAC and AES-GCM cannot be broken. ProVerif checks how they are
  put together, not the algorithms (those are FIPS 203 and 204), and not the Python code.
- The keys are pinned correctly at the start, and the identity keys of the server and the honest sites are not stolen.
- The model follows the code by hand. `tests/test_formal_model.py` fails if a handshake field is added or removed in
  `channel.py`, as a reminder to update the proof.

## Changed after the first runs

- The expected answers were written before the first run. The query on the two session keys was then split into S3 to S6,
  and the expected lists were split with it.
- In the first version the server sent signed models only to honest sites, so ProVerif found no stolen update (S2) when the
  site skips the server's signature. Now the attacker's own sites get signed models too, as they would in a real run,
  and the attack is found.
- A sixth weakened copy was dropped: "the server signs only its own message, not the whole handshake". ProVerif had not
  finished it after about two minutes, when it was stopped. So this proof does not show that this protection is needed.

## What it does not cover

- **Part 2 (15 Jan):** old sessions if an identity key leaks later, downgrade between settings, and the case where only one of
  ML-KEM and X25519 breaks. Here every party uses the same settings, `default` or `cnsa2`.
- More than one model in each direction: the sequence numbers and rounds of a longer session are checked by
  `tests/test_pq_channel.py` and the link attacks, not by this proof.
- Availability, message sizes and timing, and a real site that sends a poisoned update.
