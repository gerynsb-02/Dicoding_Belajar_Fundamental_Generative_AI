import torch
import torch.nn as nn 


d_model = 512
vocab_size = 1000
seq_length = 10
batch_size = 1

# Input embedding dan positional encoding 


# Contoh input token (shape: [sequence_length, batch_size])
src = torch.randint(0, vocab_size, (seq_length, batch_size))

# Embedding layer: token ID → vektor
embedding = nn.Embedding(vocab_size, d_model)
src_emd = embedding(src)

# Penambahan positional encoding (dalam praktiknya, positional encoding dihitung secara khusus)
src_emb = src_emb # [placeholder untuk ilustrasi alur]

# --- Encoder ---

encoder_layer = nn.TransformerEncoderLayer(
    d_model = d_model,
    nhead = 8
)

transformer_encoder = nn.TransformerEncoder(
    encoder_layer,
    num_layers = 6
)

# Encoder menghasilkan representasi konteks dari input
memory = transformer_encoder(src_emb)

# --- Decoder Input ---

tgt = torch.randint(0, vocab_size, (seq_length, batch_size))
tgt_emb = embedding(tgt)

# --- Decoder ---

decoder_layer = nn.TransformerDecoderLayer(
    d_model = d_model, 
    nhead = 8
)

transformer_decoder = nn.TransformerDecoder(
    decoder_layer, 
    num_layers=6
)


# Decoder menggunakan output encoder sebagai konteks
decoder_output = transformer_decoder(tgt_emb, memory)

# --- Output Projection ---
output_linear = nn.Linear(d_model, vocab_size)
logits = output_linear(decoder_output)
# Softmax digunakan di sini untuk ilustrasi probabilitas
probs = torch.softmax(logits, dim=-1)
print("Bentuk Output Akhir:", probs.shape)
# [sequence_length, batch_size, vocab_size]
