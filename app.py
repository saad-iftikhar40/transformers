import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from tokenizers import Tokenizer

# --- CONFIGURATION ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
VOCAB_SIZE = 16000
EMB_SIZE = 512
NHEAD = 8
FFN_HID_DIM = 512
NUM_ENCODER_LAYERS = 3
NUM_DECODER_LAYERS = 3
DROPOUT = 0.3

# --- MODEL DEFINITION (Must match your training architecture) ---
class PositionalEncoding(nn.Module):
    def __init__(self, emb_size, dropout, maxlen=5000):
        super(PositionalEncoding, self).__init__()
        den = torch.exp(-torch.arange(0, emb_size, 2) * math.log(10000) / emb_size)
        pos = torch.arange(0, maxlen).reshape(maxlen, 1)
        pos_embedding = torch.zeros((maxlen, emb_size))
        pos_embedding[:, 0::2] = torch.sin(pos * den)
        pos_embedding[:, 1::2] = torch.cos(pos * den)
        pos_embedding = pos_embedding.unsqueeze(-2)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('pos_embedding', pos_embedding)

    def forward(self, token_embedding):
        return self.dropout(token_embedding + self.pos_embedding[:token_embedding.size(0), :])

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, emb_size):
        super(TokenEmbedding, self).__init__()
        self.embedding = nn.Embedding(vocab_size, emb_size)
        self.emb_size = emb_size

    def forward(self, tokens):
        return self.embedding(tokens.long()) * math.sqrt(self.emb_size)

class Seq2SeqTransformer(nn.Module):
    def __init__(self, num_encoder_layers, num_decoder_layers, emb_size,
                 nhead, src_vocab_size, tgt_vocab_size, dim_feedforward, dropout=0.1):
        super(Seq2SeqTransformer, self).__init__()
        self.transformer = nn.Transformer(d_model=emb_size,
                                          nhead=nhead,
                                          num_encoder_layers=num_encoder_layers,
                                          num_decoder_layers=num_decoder_layers,
                                          dim_feedforward=dim_feedforward,
                                          dropout=dropout,
                                          batch_first=True)
        self.generator = nn.Linear(emb_size, tgt_vocab_size)
        self.src_tok_emb = TokenEmbedding(src_vocab_size, emb_size)
        self.tgt_tok_emb = TokenEmbedding(tgt_vocab_size, emb_size)
        self.positional_encoding = PositionalEncoding(emb_size, dropout=dropout)

    def forward(self, src, trg, src_mask, tgt_mask, src_padding_mask, tgt_padding_mask, memory_key_padding_mask):
        src_emb = self.positional_encoding(self.src_tok_emb(src))
        tgt_emb = self.positional_encoding(self.tgt_tok_emb(trg))
        outs = self.transformer(src_emb, tgt_emb, src_mask, tgt_mask, None,
                                src_padding_mask, tgt_padding_mask, memory_key_padding_mask)
        return self.generator(outs)

    def encode(self, src, src_mask):
        return self.transformer.encoder(self.positional_encoding(self.src_tok_emb(src)), src_mask)

    def decode(self, tgt, memory, tgt_mask):
        return self.transformer.decoder(self.positional_encoding(self.tgt_tok_emb(tgt)), memory, tgt_mask)

def generate_square_subsequent_mask(sz, device):
    mask = (torch.triu(torch.ones((sz, sz), device=device)) == 1).transpose(0, 1)
    mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
    return mask

# --- LOAD RESOURCES ---
@st.cache_resource
def load_resources():
    en_tok = Tokenizer.from_file("tokenizer/eng_tokenizer.json")
    ur_tok = Tokenizer.from_file("tokenizer/ur_tokenizer.json")
    
    model = Seq2SeqTransformer(NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS, EMB_SIZE,
                               NHEAD, en_tok.get_vocab_size(), ur_tok.get_vocab_size(), 
                               FFN_HID_DIM, DROPOUT).to(DEVICE)
    
    model.load_state_dict(torch.load('model/best_model_checkpoint.pth', map_location=DEVICE, weights_only=True))
    model.eval()
    
    return model, en_tok, ur_tok

model, en_tokenizer, ur_tokenizer = load_resources()

BOS_IDX = en_tokenizer.token_to_id("[BOS]")
EOS_IDX = en_tokenizer.token_to_id("[EOS]")
PAD_IDX = en_tokenizer.token_to_id("[PAD]")

# --- TRANSLATION LOGIC ---
def translate_sentence(src_sentence, max_len=50, beam_width=3):
    src_encoded = en_tokenizer.encode(src_sentence.lower()).ids
    src_tensor = torch.tensor([BOS_IDX] + src_encoded + [EOS_IDX]).unsqueeze(0).to(DEVICE)
    src_mask = (torch.zeros(src_tensor.shape[1], src_tensor.shape[1])).type(torch.bool).to(DEVICE)
    
    with torch.no_grad(): 
        memory = model.encode(src_tensor, src_mask)
        
    beams = [(torch.tensor([[BOS_IDX]], dtype=torch.long, device=DEVICE), 0.0)]
    completed_beams = []
    
    for _ in range(max_len):
        new_beams = []
        for seq, score in beams:
            if seq[0, -1].item() == EOS_IDX:
                completed_beams.append((seq, score))
                continue
                
            tgt_mask = (generate_square_subsequent_mask(seq.size(1), DEVICE).type(torch.bool)).to(DEVICE)
            
            with torch.no_grad(): 
                out = model.decode(seq, memory, tgt_mask)
                prob = model.generator(out[:, -1])
                log_probs = F.log_softmax(prob, dim=-1)
            
            topk_log_probs, topk_indices = torch.topk(log_probs, beam_width, dim=-1)
            
            for i in range(beam_width):
                next_word = topk_indices[0, i].unsqueeze(0).unsqueeze(0)
                new_seq = torch.cat([seq, next_word], dim=1)
                new_score = score + topk_log_probs[0, i].item()
                new_beams.append((new_seq, new_score))
        
        beams = sorted(new_beams, key=lambda x: x[1], reverse=True)[:beam_width]
        if len(completed_beams) >= beam_width:
            break
            
    if len(completed_beams) == 0:
        completed_beams = beams
        
    best_seq = sorted(completed_beams, key=lambda x: x[1], reverse=True)[0][0]
    translated_tokens = best_seq.squeeze(0).tolist()
    
    return ur_tokenizer.decode([tok for tok in translated_tokens if tok not in [BOS_IDX, EOS_IDX, PAD_IDX]])

# --- STREAMLIT UI ---
st.set_page_config(page_title="Translator", page_icon="✨", layout="centered")

st.title("✨ English to Urdu Translator")
st.caption("Powered by your custom Transformer model")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            # English text (Left aligned, default)
            st.markdown(message["content"])
        else:
            # Urdu text (Right aligned, RTL direction)
            urdu_html = f"""
            <div dir="rtl" style="text-align: right; font-family: 'Jameel Noori Nastaleeq', 'Nafees Web Naskh', Arial, sans-serif; font-size: 1.5em; line-height: 1.8;">
                {message['content']}
            </div>
            """
            st.markdown(urdu_html, unsafe_allow_html=True)

# Accept user input
if prompt := st.chat_input("Enter English text to translate..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)

    # Display assistant response
    with st.chat_message("assistant"):
        with st.spinner("Translating..."):
            translation = translate_sentence(prompt)
            
            urdu_html = f"""
            <div dir="rtl" style="text-align: right; font-family: 'Jameel Noori Nastaleeq', 'Nafees Web Naskh', Arial, sans-serif; font-size: 1.5em; line-height: 1.8;">
                {translation}
            </div>
            """
            st.markdown(urdu_html, unsafe_allow_html=True)
            
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": translation})