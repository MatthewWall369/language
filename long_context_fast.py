import re
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DeltaConvLM + FFN (word-level, sliding windows) — same trunk as long_context_mlp.py
#
# Embedding → LayerNorm → δ(h_n) → + h → LayerNorm → FFN (dim→ffn_mult·dim→dim) + u
#   → LayerNorm → Dense(vocab)
#
# “fast” here = small word vocab + no BPE/transformers deps; δ is a single pass (not 3× in-place).
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class DeltaConvBlock(layers.Layer):
    """Causal fused_t = M_t - mean(Δ)_t on the normalized embedding stream."""

    def __init__(self, dim, **kwargs):
        super().__init__(**kwargs)
        self.dim = int(dim)

    def call(self, h, training=None):
        seq_len = tf.shape(h)[1]
        x_prev = tf.pad(h[:, :-1, :], [[0, 0], [1, 0], [0, 0]])
        delta = x_prev - h
        counts = tf.cast(tf.range(1, seq_len + 1), tf.float32)
        counts = tf.reshape(counts, [1, -1, 1])
        mean_delta = tf.cumsum(delta, axis=1) / counts
        M = tf.cumsum(h, axis=1) / counts
        return M - mean_delta

    def init_state(self):
        z = tf.zeros((1, self.dim))
        return dict(M=z, mean_delta=z, x_prev=z, count=0)

    def step(self, h, state):
        delta = state['x_prev'] - h
        count = tf.cast(state['count'] + 1, tf.float32)
        M = (state['M'] * (count - 1) + h) / count
        mean_delta = state['mean_delta'] + (delta - state['mean_delta']) / count
        fused = M - mean_delta
        new_state = dict(
            M=M,
            mean_delta=mean_delta,
            x_prev=h,
            count=state['count'] + 1,
        )
        return fused, new_state


class DeltaConvLM(keras.Model):
    def __init__(
        self,
        dim=256,
        W=3,
        vocab=4096,
        depth=2,
        dropout=0.1,
        ffn_mult=4.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.dim = int(dim)
        self.W = W
        self.vocab = int(vocab)
        self.ffn_mult = float(ffn_mult)
        d_ff = max(1, int(self.dim * self.ffn_mult))
        self.embed = layers.Embedding(self.vocab, self.dim)
        self.norm_embed = layers.LayerNormalization()
        self.delta = DeltaConvBlock(self.dim)
        self.norm_mid = layers.LayerNormalization()
        self.ff1 = layers.Dense(d_ff, activation='gelu')
        self.ff2 = layers.Dense(self.dim)
        self.norm_pre_logits = layers.LayerNormalization()
        self.proj_out = layers.Dense(self.vocab)

    def call(self, x, training=False):
        h = self.embed(x)
        h_n = self.norm_embed(h, training=training)
        fused = self.delta(h_n)
        z = fused + h
        u = self.norm_mid(z, training=training)
        m = self.ff2(self.ff1(u))
        v = u + m
        w = self.norm_pre_logits(v, training=training)
        return self.proj_out(w)

    def init_state(self):
        return dict(delta=self.delta.init_state())

    def step(self, token, state, training=False):
        h = self.embed(token)[:, 0, :]
        h_n = self.norm_embed(h, training=training)
        fused, dstate = self.delta.step(h_n, state['delta'])
        z = fused + h
        u = self.norm_mid(z, training=training)
        m = self.ff2(self.ff1(u))
        v = u + m
        w = self.norm_pre_logits(v, training=training)
        return self.proj_out(w), dict(delta=dstate)

    def generate(self, prompt, word2id, id2word, unk_id, max_new=512, temperature=0.8, top_k=8,
                 stream=True, state=None):
        if isinstance(prompt, str):
            ids = [word2id.get(w, unk_id) for w in tokenize_words(prompt)]
        else:
            ids = list(prompt)
        if not ids:
            ids = [unk_id]
        if state is None:
            state = self.init_state()
        for b in ids[:-1]:
            _, state = self.step(tf.constant([[b]], dtype=tf.int32), state, training=False)
        current = ids[-1]
        out_ids = []
        for _ in range(max_new):
            logits, state = self.step(tf.constant([[current]], dtype=tf.int32), state, training=False)
            logits = logits[0]
            if temperature > 0:
                logits = logits / temperature
            if top_k:
                n = int(logits.shape[0])
                k = min(top_k, max(1, n))
                vals, _ = tf.math.top_k(logits, k=k)
                logits = tf.where(logits < vals[-1], -1e9, logits)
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
# ── config ────────────────────────────────────────────────────
QUICK = '--demo' in sys.argv
W = 3
DIM = 128
FFN_MULT = 4.0
DEPTH = 2
SEQ_LEN = 128
BATCH = 64
LR = 3e-3
EPOCHS = 3 if QUICK else 100
d_ff = int(DIM * FFN_MULT)
# ── data: word-level; vocab from full text before split (avoids val OOV blow-up) ─
def tokenize_words(text):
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


path = 'text_cleaned.txt'
text = open(path, encoding='utf-8').read()
words = tokenize_words(text)
UNK = '<unk>'
NL = '\n'
vocab_list = [UNK, NL] + sorted(set(words) - {UNK, NL})
word2id = {w: i for i, w in enumerate(vocab_list)}
unk_id = word2id[UNK]
id2word = np.array(vocab_list, dtype=object)
VOCAB = len(vocab_list)
split = int(len(words) * 0.95)
train_words, val_words = words[:split], words[split:]
raw_tr = np.array([word2id[w] for w in train_words], dtype=np.int32)
raw_va = np.array([word2id[w] for w in val_words], dtype=np.int32)
print(
    f'Data | vocab={VOCAB:,} | d_model={DIM} d_ff={d_ff} | train tok {len(raw_tr):,} | val {len(raw_va):,}',
)


def make_ds(raw, seq_len, batch):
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
val_ds = make_ds(raw_va, SEQ_LEN, BATCH)
# ── build ─────────────────────────────────────────────────────
model = DeltaConvLM(dim=DIM, W=W, vocab=VOCAB, depth=DEPTH, ffn_mult=FFN_MULT)
model.compile(
    optimizer=keras.optimizers.Adam(LR),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy'],
)
_ = model(tf.zeros((1, SEQ_LEN), dtype=tf.int32))
total = sum(np.prod(v.shape) for v in model.trainable_variables)
print(f'DeltaConvLM+MLP (fast words) | dim={DIM} ffn={FFN_MULT}× | vocab={VOCAB} | params={total:,}')
callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
]
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)
# ── generation ────────────────────────────────────────────────
print('\n--- Sample ---')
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
    print(f'   [tokens seen: {state["delta"]["count"]}]')
