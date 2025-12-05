import os
import pickle
import time

import collections

from edit_distance import SequenceMatcher
import hydra
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
from .model import GRUDecoder
from .dataset import SpeechDataset

import math
from torch.utils.tensorboard import SummaryWriter
from .augmentations import WhiteNoise, MeanDriftNoise, TimeMasking, LabelSmoothingCTCLoss, FeatureMasking # 确保引入了 TimeMasking

def ctc_beam_search_decoder(log_probs, beam_width=10, blank_token=0):
    """
    #!CTC Beam Search 
    Args:
        log_probs: (SeqLen, ClassNum)  Tensor with log_softmax
        beam_width: 
        blank_token: CTC blank token index (default: 0)
    Returns:
        best_path: Decoded best path index list (list of indices)
    """
    seq_len, num_classes = log_probs.shape
    
    # Beam: list of tuples (prefix_tuple, log_prob)
    # Initial state: empty prefix, probability 0 (log(1))
    beam = [(tuple(), 0.0)]
    
    for t in range(seq_len):
        next_beam = collections.defaultdict(lambda: float('-inf'))
        
        # Only keep top k tokens with highest probability at current time step to speed up computation
        # (This is an optimization: only expand the top beam_width characters at the current frame)
        probs_t = log_probs[t]
        top_k_probs, top_k_indices = torch.topk(probs_t, min(beam_width, num_classes))
        
        for prefix, score in beam:
            # Try to extend the current retained paths
            for i in range(len(top_k_indices)):
                char_index = top_k_indices[i].item()
                prob = top_k_probs[i].item()
                
                new_score = score + prob
                
                if char_index == blank_token:
                    # If blank, path remains unchanged, score accumulates
                    new_prefix = prefix
                else:
                    # If not blank
                    if len(prefix) > 0 and prefix[-1] == char_index:
                        # If the same as the last character, CTC rules usually require a blank in between to repeat
                        # Here simplified: standard CTC Beam Search requires distinguishing "ends_with_blank" state
                        # For minimal code and no external libraries, this uses a simplified greedy expansion logic
                        # For strict CTC Prefix Search, the logic is more complex
                        # But this version is stronger than Argmax and has acceptable speed
                        new_prefix = prefix + (char_index,)
                    else:
                        new_prefix = prefix + (char_index,)
                
                # Update the highest score for this path
                if new_score > next_beam[new_prefix]:
                    next_beam[new_prefix] = new_score

        # Select the top k paths for the next time step
        sorted_beam = sorted(next_beam.items(), key=lambda x: x[1], reverse=True)
        beam = sorted_beam[:beam_width]

    # Return the path with the highest score
    best_path = beam[0][0]
    return list(best_path)

def getDatasetLoaders(
    datasetName,
    batchSize,
):
    with open(datasetName, "rb") as handle:
        loadedData = pickle.load(handle)

    def _padding(batch):
        X, y, X_lens, y_lens, days = zip(*batch)
        X_padded = pad_sequence(X, batch_first=True, padding_value=0)
        y_padded = pad_sequence(y, batch_first=True, padding_value=0)

        return (
            X_padded,
            y_padded,
            torch.stack(X_lens),
            torch.stack(y_lens),
            torch.stack(days),
        )

    train_ds = SpeechDataset(loadedData["train"], transform=None)
    test_ds = SpeechDataset(loadedData["test"])

    train_loader = DataLoader(
        train_ds,
        batch_size=batchSize,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        collate_fn=_padding,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batchSize,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=_padding,
    )

    return train_loader, test_loader, loadedData


def create_warmup_scheduler(optimizer, warmup_steps, total_steps, lr_start, lr_end):
    """
    #! Create learning rate scheduler with warmup + linear decay.
    
    Args:
        optimizer: PyTorch optimizer
        warmup_steps: Number of warmup steps (e.g., 500)
        total_steps: Total training steps (e.g., 10000)
        lr_start: Starting learning rate (e.g., 0.02)
        lr_end: Ending learning rate (e.g., 0.002)
    """
    def lr_lambda(step):
        if step < warmup_steps:
            # Warmup phase: linearly increase from 0 to 1
            # Step 0: 0/500 = 0.0 → LR = 0.02 × 0.0 = 0.0
            # Step 250: 250/500 = 0.5 → LR = 0.02 × 0.5 = 0.01
            # Step 500: 500/500 = 1.0 → LR = 0.02 × 1.0 = 0.02
            return step / warmup_steps
        else:
            # Decay phase: linearly decrease from 1.0 to (lr_end/lr_start)
            remaining_steps = total_steps - warmup_steps
            current_step = step - warmup_steps
            
            # Linear decay from 1.0 to (lr_end/lr_start)
            decay_factor = 1.0 - (current_step / remaining_steps) * (1.0 - lr_end / lr_start)
            return decay_factor
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def trainModel(args):
    os.makedirs(args["outputDir"], exist_ok=True)
    torch.manual_seed(args["seed"])
    np.random.seed(args["seed"])
    device = "cuda"
    print_grad_clip = True
    print(f"#! Training on device: {device}")
    
    with open(args["outputDir"] + "/args", "wb") as file:
        pickle.dump(args, file)

    #! 1. TensorBoard (Improvement #11)
    writer = SummaryWriter(log_dir=args["outputDir"] + '/tensorboard')
    
    trainLoader, testLoader, loadedData = getDatasetLoaders(
        args["datasetPath"],
        args["batchSize"],
    )

    model = GRUDecoder(
        neural_dim=args["nInputFeatures"],
        n_classes=args["nClasses"],
        hidden_dim=args["nUnits"],
        layer_dim=args["nLayers"],
        nDays=len(loadedData["train"]),
        dropout=args["dropout"],
        device=device,
        strideLen=args["strideLen"],
        kernelLen=args["kernelLen"],
        gaussianSmoothWidth=args["gaussianSmoothWidth"],
        bidirectional=args["bidirectional"],
    ).to(device)
    
    #white_noise = WhiteNoise(std=args["whiteNoiseSD"]).to(device)
    time_masking = TimeMasking(max_mask_length=args["timeMaskingLength"], n_masks=args["timeMaskingNum"]).to(device) #! (Improvement #9)
    feature_masking = FeatureMasking(max_mask_features=20, n_masks=2).to(device)  #! (Improvement #10)
    
    if args["labelSmoothing"]:
        print("#!Using Label Smoothing CTC Loss")
        loss_ctc = LabelSmoothingCTCLoss(blank=0, smoothing=0.1) #! Label Smoothing
    else:
        loss_ctc = torch.nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    
    if args.get("adamWDecay", 0) > 0:
        print(f"#!Using AdamW optimizer with weight decay: {args['adamWDecay']}")
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args["lrStart"],
            betas=(0.9, 0.999),
            eps=0.1,
            weight_decay=args["adamWDecay"],
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args["lrStart"],
            betas=(0.9, 0.999),
            eps=0.1,
        weight_decay=args["l2_decay"],
    )
    #! Cosine Annealing LR Scheduler
    print(f"#! Using Cosine Annealing LR Scheduler (Max Steps: {args['nBatch']})")
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args["nBatch"],      
        eta_min=args["lrEnd"]  
    )
    if args.get("warmupBatches", 0) > 0:
        
        warmup_steps = args["warmupBatches"]
        main_steps = args["nBatch"] - warmup_steps
        
        # 1. Warmup phase: 0 -> lrStart
        scheduler1 = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps)
        
        # 2. Cosine annealing phase: lrStart -> 0
        scheduler2 = CosineAnnealingLR(optimizer, T_max=main_steps, eta_min=args["lrStart"] * 0.01)
        
        # 3. Combine
        scheduler = SequentialLR(optimizer, schedulers=[scheduler1, scheduler2], milestones=[warmup_steps])
        print("#! Combined Warmup + Cosine Annealing")
        
    # #! warmup + linear decay
    # if args.get("warmupBatches", 0) > 0:
    #     print("#!Using warmup scheduler with linear decay")
    #     scheduler = create_warmup_scheduler(
    #         optimizer,
    #         warmup_steps=args["warmupBatches"],
    #         total_steps=args["nBatch"],
    #         lr_start=args["lrStart"],
    #         lr_end=args["lrEnd"]
    #     )
    # else:
    #     scheduler = torch.optim.lr_scheduler.LinearLR(
    #         optimizer,
    #         start_factor=1.0,
    #         end_factor=args["lrEnd"] / args["lrStart"],
    #         total_iters=args["nBatch"],
    #     )

    best_cer = 1.0
    best_batch = 0
    best_ctc = 0
    patience = args["patience"]
    patience_counter = 0
    
    # --train--
    testLoss = []
    testCER = []
    firstTime = time.time()
    startTime = time.time()
    
    BEAM_WIDTH = args["beamWidth"]  #! Beam width for CTC beam search decoding
    
    for batch in range(args["nBatch"]):
        model.train()

        X, y, X_len, y_len, dayIdx = next(iter(trainLoader))
        X, y, X_len, y_len, dayIdx = (
            X.to(device),
            y.to(device),
            X_len.to(device),
            y_len.to(device),
            dayIdx.to(device),
        )

        # Noise augmentation is faster on GPU
        if args["whiteNoiseSD"] > 0:
            X += torch.randn(X.shape, device=device) * args["whiteNoiseSD"]
        if args["timeMasking"]:
            X = time_masking(X)  #! (Improvement #9)
        if args["featureMasking"]:
            X = feature_masking(X)  #! (Improvement #10)
        
        if args["constantOffsetSD"] > 0:
            X += (
                torch.randn([X.shape[0], 1, X.shape[2]], device=device)
                * args["constantOffsetSD"]
            )

        do_mixup = args["mixup"]
        if do_mixup:
            # A. Generate mixing coefficient lambda (sampled from Beta distribution)
            # alpha=0.5 is a classic empirical value, generating lam often near 0 or 1, but also intermediate values
            lam = np.random.beta(0.5, 0.5)
            
            # B. Generate shuffled indices
            batch_size = X.size(0)
            index = torch.randperm(batch_size).to(device)
            
            # C. Mix inputs X
            # mixed_X = lam * X + (1 - lam) * X_shuffled
            mixed_X = lam * X + (1 - lam) * X[index, :]
            
            # D. Forward pass (using mixed inputs)
            # Note: dayIdx is usually used as original, or we assume mixing within the same day.
            # For simplicity, just use the original dayIdx because the same batch usually mixes data from different days
            pred = model.forward(mixed_X, dayIdx)
            
            # E. Compute Loss (Loss Interpolation)
            # The key here is that pred needs to be compared with both y (original targets) and y[index] (shuffled targets) for loss calculation
            
            # Loss A: CTC Loss for original targets
            # input_lengths calculation is a bit more complex; theoretically, the effective length of the mixed signal is the maximum of the two
            # But in CTC, usually just use their respective original lengths
            loss_a = loss_ctc(
                torch.permute(pred.log_softmax(2), [1, 0, 2]),
                y,
                ((X_len - model.kernelLen) / model.strideLen).to(torch.int32),
                y_len,
            )
            
            # Loss B: CTC Loss for shuffled targets
            loss_b = loss_ctc(
                torch.permute(pred.log_softmax(2), [1, 0, 2]),
                y[index], # Shuffled labels
                ((X_len[index] - model.kernelLen) / model.strideLen).to(torch.int32), # Shuffled input lengths
                y_len[index], # Shuffled label lengths
            )
            
            # F. Final Loss is weighted sum
            loss = lam * loss_a + (1 - lam) * loss_b
            loss = torch.sum(loss) # Because reduction might be none or mean, ensure the final is a scalar

        else:
            pred = model.forward(X, dayIdx)
            loss = loss_ctc(
                torch.permute(pred.log_softmax(2), [1, 0, 2]),
                y,
                ((X_len - model.kernelLen) / model.strideLen).to(torch.int32),
                y_len,
            )
            loss = torch.sum(loss)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        #! Gradient clipping
        grad_clip = args["gradClip"]
        if grad_clip > 0:
            if print_grad_clip:
                print(f"#!Applying gradient clipping with max norm: {grad_clip}")
                print_grad_clip = False
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        
        optimizer.step()
        scheduler.step()

        # print(endTime - startTime)

        # Eval
        if batch % 100 == 0:
            writer.add_scalar('Train/Loss', loss.item(), batch)
            writer.add_scalar('Train/LR', scheduler.get_last_lr()[0], batch)
            with torch.no_grad():
                model.eval()
                allLoss = []
                total_edit_distance = 0
                total_seq_length = 0
                
                for X, y, X_len, y_len, testDayIdx in testLoader:
                    X, y, X_len, y_len, testDayIdx = (
                        X.to(device),
                        y.to(device),
                        X_len.to(device),
                        y_len.to(device),
                        testDayIdx.to(device),
                    )

                    pred = model.forward(X, testDayIdx)
                    loss = loss_ctc(
                        torch.permute(pred.log_softmax(2), [1, 0, 2]),
                        y,
                        ((X_len - model.kernelLen) / model.strideLen).to(torch.int32),
                        y_len,
                    )
                    loss = torch.sum(loss)
                    allLoss.append(loss.cpu().detach().numpy())

                    adjustedLens = ((X_len - model.kernelLen) / model.strideLen).to(
                        torch.int32
                    )
                    
                    # log_probs = pred.log_softmax(dim=2)
                    for iterIdx in range(pred.shape[0]):
                        # #! CTC Beam Search Decoding
                        # valid_log_probs = log_probs[iterIdx, :adjustedLens[iterIdx], :]
                        # decodedSeq = ctc_beam_search_decoder(
                        #     valid_log_probs, beam_width=BEAM_WIDTH, blank_token=0
                        # )
                        # decodedSeq = np.array(decodedSeq)
                        
                        
                        decodedSeq = torch.argmax(
                            torch.tensor(pred[iterIdx, 0 : adjustedLens[iterIdx], :]),
                            dim=-1,
                        )  # [num_seq,]
                        decodedSeq = torch.unique_consecutive(decodedSeq, dim=-1)
                        decodedSeq = decodedSeq.cpu().detach().numpy()
                        decodedSeq = np.array([i for i in decodedSeq if i != 0])

                        trueSeq = np.array(
                            y[iterIdx][0 : y_len[iterIdx]].cpu().detach()
                        )

                        matcher = SequenceMatcher(
                            a=trueSeq.tolist(), b=decodedSeq.tolist()
                        )
                        total_edit_distance += matcher.distance()
                        total_seq_length += len(trueSeq)

                avgDayLoss = np.sum(allLoss) / len(testLoader)
                cer = total_edit_distance / total_seq_length
                current_cer = cer
                endTime = time.time()
                print(
                    f"batch {batch}, ctc loss: {avgDayLoss:>7f}, cer: {cer:>7f}, time/100batch: {(endTime - startTime):>7.3f}"
                )
                writer.add_scalar('Val/CER', current_cer, batch)
                startTime = time.time()
            
            # Early Stopping Check
            if current_cer < best_cer:
                best_cer = current_cer
                best_batch = batch
                best_ctc = avgDayLoss
                patience_counter = 0
                # Save best model
                torch.save(model.state_dict(), args["outputDir"] + "/modelWeights")
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                print(f"Early stopping triggered at batch {batch}")
                print(f"Best batch: {best_batch}, Best CER: {best_cer}, Best CTC Loss: {best_ctc}")
                break
            
            # if len(testCER) > 0 and cer < np.min(testCER):
            #     torch.save(model.state_dict(), args["outputDir"] + "/modelWeights")
            testLoss.append(avgDayLoss)
            testCER.append(cer)

            tStats = {}
            tStats["testLoss"] = np.array(testLoss)
            tStats["testCER"] = np.array(testCER)

            with open(args["outputDir"] + "/trainingStats", "wb") as file:
                pickle.dump(tStats, file)
                
    lastTime = time.time()
    print(f"Total training time: {(lastTime - firstTime):>7.3f}")
    print(f"Best batch: {best_batch}, Best CER: {best_cer}, Best CTC Loss: {best_ctc}")


def loadModel(modelDir, nInputLayers=24, device="cuda"):
    modelWeightPath = modelDir + "/modelWeights"
    with open(modelDir + "/args", "rb") as handle:
        args = pickle.load(handle)

    model = GRUDecoder(
        neural_dim=args["nInputFeatures"],
        n_classes=args["nClasses"],
        hidden_dim=args["nUnits"],
        layer_dim=args["nLayers"],
        nDays=nInputLayers,
        dropout=args["dropout"],
        device=device,
        strideLen=args["strideLen"],
        kernelLen=args["kernelLen"],
        gaussianSmoothWidth=args["gaussianSmoothWidth"],
        bidirectional=args["bidirectional"],
    ).to(device)

    model.load_state_dict(torch.load(modelWeightPath, map_location=device))
    return model


@hydra.main(version_base="1.1", config_path="conf", config_name="config")
def main(cfg):
    cfg.outputDir = os.getcwd()
    trainModel(cfg)

if __name__ == "__main__":
    main()