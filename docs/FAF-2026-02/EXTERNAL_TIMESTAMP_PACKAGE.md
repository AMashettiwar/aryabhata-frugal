# FAF-2026-02 — External Timestamp Package

Gate **G7 has not passed** and is not passed by anything in this document.
This is the package a person with write access runs to *make* it pass. Until
one of the procedures below has been executed by someone outside this
environment and its receipt committed, the FAF-2026-02 freeze is a **local
attestation only**.

---

## 1. Why the gate is open

The freeze in `results/FAF-2026-02/freeze.json` records SHA-256 hashes of the
preregistration, the architecture specs, the benchmark adapters, the split
contents, the analysis code and the environment lockfile. That file proves
*internal* consistency: it can detect that an input changed after the study was
sealed.

It cannot prove *when* it was written. Every hash in it was produced by the
same process that could, in principle, rewrite it. A freeze that the freezing
party can silently redate is not evidence against outcome-dependent editing —
which is the entire reason preregistration exists.

An external timestamp fixes exactly this and nothing else: it places the freeze
hash in a record held by a party with no stake in the result and no ability to
backdate it.

### What was attempted here

| Attempt | Result |
|---|---|
| `git push -u origin claude/awesome-ramanujan-re4o6c` | HTTP 403 |
| `mcp__github__create_branch` | HTTP 403 `Resource not accessible by integration` |
| GitHub API read (`get_file_contents`) | HTTP 200 |

Read access works and write access does not, so this is an **authorization**
limit, not a network fault. Retrying does not change an authorization decision,
and no retry schedule is proposed. The blocker is a credential this environment
was not given.

**This gate must not be downgraded to advisory, waived, or marked passed on the
strength of a local hash.** It is declared blocking in
`foundry/experiments/faf_2026_02.py` with `passed=False` hard-coded, and
`tests/test_foundry_seq2seq.py` asserts that it cannot be flipped by
configuration.

---

## 2. What to timestamp

One value: the `table_sha256` field of `results/FAF-2026-02/gate_table.json`,
which transitively covers the freeze, the power analysis, the pilot report and
the baseline reproduction.

Print it with:

```bash
PYTHONPATH=. python3 -c "
import json,pathlib
d=json.loads(pathlib.Path('results/FAF-2026-02/gate_table.json').read_text())
print(d['table_sha256'])"
```

Recompute it from scratch — do not trust the stored field — with:

```bash
PYTHONPATH=. python3 -c "
import json,pathlib
from foundry.provenance.hashing import hash_json
d=json.loads(pathlib.Path('results/FAF-2026-02/gate_table.json').read_text())
stored=d.pop('table_sha256')
print('stored    ', stored)
print('recomputed', hash_json(d))
print('match     ', stored==hash_json(d))"
```

---

## 3. Procedures

Any **one** of these satisfies G7. They are listed cheapest first. Procedure A
is the weakest — it proves only that a party who controls the repository saw
the hash — and C is the strongest.

### A. Git push to a hosted remote

```bash
git push -u origin claude/awesome-ramanujan-re4o6c
```

Then record the commit SHA and the push time reported by the host. This binds
the freeze to a commit whose parent chain the host also holds.

Note the weakness plainly: a repository owner can force-push and rewrite
history. Use A only when B or C is unavailable, and say in the writeup that
this is what was used.

### B. RFC 3161 trusted timestamp

```bash
HASH=$(PYTHONPATH=. python3 -c "
import json,pathlib
print(json.loads(pathlib.Path('results/FAF-2026-02/gate_table.json').read_text())['table_sha256'])")

printf '%s' "$HASH" > gate_hash.txt
openssl ts -query -data gate_hash.txt -sha256 -cert -out request.tsq
curl -s -H 'Content-Type: application/timestamp-query' \
     --data-binary @request.tsq \
     https://freetsa.org/tsr > response.tsr
openssl ts -reply -in response.tsr -text | head -20
```

Commit `gate_hash.txt` and `response.tsr` to
`results/FAF-2026-02/timestamp/`. Verification by a third party:

```bash
curl -s -o tsa.crt   https://freetsa.org/files/tsa.crt
curl -s -o cacert.pem https://freetsa.org/files/cacert.pem
openssl ts -verify -data gate_hash.txt -in response.tsr \
        -CAfile cacert.pem -untrusted tsa.crt
```

Any RFC 3161 authority is acceptable; freetsa.org is named because it needs no
account.

### C. Public preregistration registry

Deposit the hypothesis, the primary metric, the seed count and the gate-table
hash with OSF (https://osf.io/prereg) or AsPredicted
(https://aspredicted.org). Record the registration DOI or URL and its
timestamp.

This is the strongest option because the registry is independent of both the
repository and the researcher, and because it also fixes the *hypothesis* in a
place that cannot be edited after results are seen — which is what a reviewer
actually wants to check.

---

## 4. Recording the receipt

Write `results/FAF-2026-02/timestamp/receipt.json`:

```json
{
  "gate": "G7",
  "procedure": "B",
  "timestamped_value": "<table_sha256>",
  "authority": "https://freetsa.org",
  "authority_time_utc": "<time reported by the authority, not local time>",
  "artifacts": ["gate_hash.txt", "response.tsr"],
  "obtained_by": "<name of the person who ran it>",
  "verification_command": "openssl ts -verify -data gate_hash.txt -in response.tsr -CAfile cacert.pem -untrusted tsa.crt"
}
```

`authority_time_utc` must be the time the *authority* reports. A locally
generated timestamp in this field defeats the purpose of the exercise and
leaves G7 open.

---

## 5. Re-running the gate

G7 is hard-coded `passed=False` because no verifier for these receipts exists
in this environment to be run honestly. Closing it is a code change, not a
configuration change, and it comes with a verifier:

1. add a `_verify_timestamp_receipt(path)` function that re-runs the
   verification command in §4 and returns its exit status — it must actually
   execute the check, not read the `procedure` field and believe it;
2. change G7 to `passed=_verify_timestamp_receipt(receipt_path)`;
3. add a test asserting that a receipt with a corrupted `timestamped_value`
   fails, and one asserting that a missing receipt fails;
4. re-run `PYTHONPATH=. python3 scripts/faf_2026_02_gates.py`.

If the hash changes after the timestamp is obtained — because any frozen input
was edited — the timestamp no longer covers the study. Re-freeze and
re-timestamp. Do not point an old receipt at new content.

---

## 6. Status

| Item | State |
|---|---|
| Freeze file written | yes, local attestation only |
| Gate-table hash computable | yes |
| External timestamp obtained | **no** |
| G7 | **open, blocking, not waivable** |
| Confirmatory study may start | **no** |
