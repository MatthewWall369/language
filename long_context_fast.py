import re
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DeltaConvLM (minimal build)
#
# Per position t (causal — only past + current token embeddings h_0..h_t):
#   x_prev[t] = h_{t-1} with x_prev[0] = 0
#   delta[t]  = x_prev[t] - h_t
#   mean_delta[t] = mean_{k=0..t}(delta[k])
#   M[t]      = mean_{k=0..t}(h[k])
#   fused[t]  = M[t] - mean_delta[t]
#   logits[t] = proj_out(fused[t])
#
# Training uses vectorized cumsums in call(); sampling uses the same math in step()
# via O(1) running means (M, mean_delta) and previous embedding x_prev.
#
# __init__ keeps W, depth, dropout for a fuller conv/MLP variant; this file only
# uses Embedding + Dense(vocab).
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class DeltaConvLM(keras.Model):
    def __init__(self, dim=256, W=3, vocab=256, depth=2, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.dim   = dim
        self.W     = W
        self.vocab = vocab
        self.embed = layers.Embedding(vocab, dim)
        self.proj_out = layers.Dense(vocab)
    # ── training forward (fully parallel, same math as step) ─────────────────
    def call(self, x, training=False):
        h = self.embed(x)  # (B, T, dim)
        seq_len = x.shape[1]
        x_prev = tf.pad(h[:, :-1, :], [[0, 0], [1, 0], [0, 0]])  # shift h right; t=0 is 0
        delta = x_prev - h
        counts = tf.cast(tf.range(1, seq_len + 1), tf.float32)
        counts = tf.reshape(counts, [1, -1, 1])
        mean_delta = tf.cumsum(delta, axis=1) / counts
        M = tf.cumsum(h, axis=1) / counts
        fused = M - mean_delta
        return self.proj_out(fused)  # (B, T, vocab)
    # ── stateful inference (one token; matches call) ───────────────────────
    def init_state(self):
        z = tf.zeros((1, self.dim))
        return dict(M=z, mean_delta=z, x_prev=z, count=0)
    def step(self, token, state):
        h = self.embed(token)[:, 0, :]  # (1, dim)
        delta = state['x_prev'] - h
        count = tf.cast(state['count'] + 1, tf.float32)
        M = (state['M'] * (count - 1) + h) / count
        mean_delta = state['mean_delta'] + (delta - state['mean_delta']) / count
        fused = M - mean_delta
        logit = self.proj_out(fused)
        new_state = dict(
            M=M,
            mean_delta=mean_delta,
            x_prev=h,
            count=state['count'] + 1,
        )
        return logit, new_state
    # ── autoregressive sampling (word ids + optional streaming to stdout) ────
    def generate(self, prompt, word2id, id2word, unk_id, max_new=512, temperature=0.8, top_k=8,
                 stream=True, state=None):
        if isinstance(prompt, str):
            ids = [word2id.get(w, unk_id) for w in tokenize_words(prompt)]
        else:
            ids = list(prompt)
        if state is None:
            state = self.init_state()
        for b in ids[:-1]:
            _, state = self.step(tf.constant([[b]], dtype=tf.int32), state)
        current = ids[-1] if ids else 0
        out_ids = []
        for _ in range(max_new):
            logits, state = self.step(tf.constant([[current]], dtype=tf.int32), state)
            logits = logits[0]
            if temperature > 0:
                logits = logits / temperature
            if top_k:
                n = int(logits.shape[0])
                k = min(top_k, max(1, n))
                vals, _ = tf.math.top_k(logits, k=k)
                logits  = tf.where(logits < vals[-1], -1e9, logits)
            current = int(tf.random.categorical(logits[None], 1)[0, 0])
            out_ids.append(current)
            if stream:
                tok = id2word[current]
                if tok == '\n':
                    print(flush=True)
                else:
                    print(tok + ' ', end='', flush=True)
        if stream:
            print()
        return word_ids_to_text(out_ids, id2word), state
# ── config (W/DEPTH unused in this slim DeltaConvLM) ──────────
QUICK = '--demo' in sys.argv
W       = 3
DIM     = 64
DEPTH   = 2
SEQ_LEN = 128
BATCH   = 64
LR      = 1e-2
EPOCHS  = 100
# ── data: word-level tokens + '\n'; <unk> and '\n' always in vocab ─────────
def tokenize_words(text):
    """Words (non-whitespace runs) and newline characters as separate tokens."""
    return re.findall(r'\S+|\n', text)


def word_ids_to_text(ids, id2word):
    s = ''
    for i in ids:
        w = id2word[i]
        if w == '\n':
            s += '\n'
        elif not s or s.endswith('\n'):
            s += w
        else:
            s += ' ' + w
    return s


path = 'text_cleaned.txt'  # e.g. tinyshakespeare.txt — any UTF-8 corpus

text = open(path, encoding='utf-8').read()
words = tokenize_words(text)
split = int(len(words) * 0.95)  # by token count, not character count
train_words, val_words = words[:split], words[split:]
UNK = '<unk>'
NL = '\n'
# Fixed leading ids: 0 = OOV, 1 = newline; rest = training types sorted lexically
vocab_list = [UNK, NL] + sorted(set(train_words) - {UNK, NL})
word2id = {w: i for i, w in enumerate(vocab_list)}
unk_id = word2id[UNK]
id2word = np.array(vocab_list, dtype=object)
VOCAB = len(vocab_list)
raw_tr = np.array([word2id.get(w, unk_id) for w in train_words], dtype=np.int32)
raw_va = np.array([word2id.get(w, unk_id) for w in val_words], dtype=np.int32)
def make_ds(raw, seq_len, batch):
    # Sliding windows: x = w[0:seq_len], y = w[1:seq_len+1] (next-token prediction)
    ds = tf.data.Dataset.from_tensor_slices(raw)
    ds = ds.window(seq_len + 1, shift=16, drop_remainder=True)
    ds = ds.flat_map(lambda w: w.batch(seq_len + 1))
    def split_fn(w):
        x = tf.ensure_shape(w[:-1], [seq_len])
        y = tf.ensure_shape(w[1:], [seq_len])
        return x, y
    ds = ds.map(split_fn)
    ds = ds.shuffle(5000).batch(batch, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
    return ds
train_ds = make_ds(raw_tr, SEQ_LEN, BATCH)
val_ds   = make_ds(raw_va, SEQ_LEN, BATCH)
# ── build (loss is next-token CE on y; model sees x only in call) ───────────
model = DeltaConvLM(dim=DIM, W=W, vocab=VOCAB, depth=DEPTH)
model.compile(
    optimizer=keras.optimizers.Adam(LR),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy'],
)
_ = model(tf.zeros((1, SEQ_LEN), dtype=tf.int32))
total = sum(np.prod(v.shape) for v in model.trainable_variables)
print(f'DeltaConvLM | dim={DIM} | W={W} | vocab={VOCAB} | depth={DEPTH} | params={total:,}')
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)
# ── generation: sample prompt then optional REPL (sys.exit if --demo) ───────
print('\n--- Sample (Tiny Shakespeare) ---')
_, _ = model.generate(
    'FIRST Citizen:\nBefore we proceed any further, hear me speak.\n\n',
    word2id, id2word, unk_id, max_new=80, temperature=0.85, top_k=30, stream=True,
)
if QUICK:
    sys.exit(0)
print('\n--- Stateful generation (Ctrl+Z Enter on Windows to stop) ---')
state = None
while True:
    prompt = input('>> ')
    _, state = model.generate(prompt, word2id, id2word, unk_id, max_new=128, temperature=0.8,
                               top_k=32, stream=True, state=state)
    print(f'   [tokens seen: {state["count"]}]')