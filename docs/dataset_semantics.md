# Dataset semantics

A positive shared-base example is built from one base plaintext `P` and a selected set of
input differences:

```text
P, P xor delta_1, ..., P xor delta_k
```

After reduced-round PRESENT encryption under the chosen key protocol, row `i` is the
64-bit ciphertext difference between the base ciphertext and the ciphertext associated
with `delta_i`.

The canonical tensor shape is:

```text
X: (number_of_examples, k, 64)
y: (number_of_examples,)
```

For the new study, each row must carry an explicit difference identifier. A permutation
must only reorder existing rows and their identifiers. It must not regenerate keys,
plaintexts, ciphertexts, labels, or train/test membership.

The negative-class construction and key protocol will be fixed before generating the final
datasets and recorded in dataset metadata.
