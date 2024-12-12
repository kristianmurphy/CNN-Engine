#=============================================

#\\ Libraries //#

import torch
import torch.nn as nn




#=============================================

#\\ Model //#

class TransformerVideoPredictor(nn.Module):
    def __init__(self, frame_dim=(640, 360), d_model=256, nhead=8, num_encoder_layers=6, num_decoder_layers=6):
        super(TransformerVideoPredictor, self).__init__()
        
        # Embedding layers for video frames and WASD inputs
        self.frame_embedding = nn.Linear(frame_dim[0] * frame_dim[1] * 3, d_model)  # Flatten and embed frames
        self.wasd_embedding = nn.Linear(4, d_model)  # Embed WASD inputs
        self.d_model = d_model
        
        # Transformer model
        self.transformer = nn.Transformer(d_model=d_model, nhead=nhead,
                                          num_encoder_layers=num_encoder_layers,
                                          num_decoder_layers=num_decoder_layers,
                                          batch_first=True)
        
        # Fully connected layer for output (next frame)
        self.output_fc = nn.Linear(d_model, frame_dim[0] * frame_dim[1] * 3)

    def forward(self, video_seq, wasd_seq):
        batch_size, seq_len, channels, height, width = video_seq.shape

        # Flatten and embed video frames
        video_seq = video_seq.reshape(batch_size, seq_len, -1)  # Shape: (batch_size, seq_len, height * width * 3)
        video_emb = self.frame_embedding(video_seq)  # Shape: (batch_size, seq_len, d_model)

        # Embed WASD sequence
        wasd_emb = self.wasd_embedding(wasd_seq)  # Shape: (batch_size, seq_len, d_model)

        # Combine video and WASD embeddings
        src = video_emb + wasd_emb  # Shape: (batch_size, seq_len, d_model)

        # Prepare target (empty sequence for prediction)
        tgt = torch.zeros(batch_size, 1, self.d_model, device=src.device)  # Start with an empty target

        # Transformer forward pass
        transformer_output = self.transformer(src=src, tgt=tgt)

        # Decode the last output from the transformer into the next frame
        output = self.output_fc(transformer_output[:, -1, :])  # Shape: (batch_size, frame_dim[0] * frame_dim[1] * 3)

        # Reshape to (batch_size, channels, height, width)
        output = output.reshape(batch_size, channels, height, width)
        return output