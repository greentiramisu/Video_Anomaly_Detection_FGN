# !pip install bar-chart-race 

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import bar_chart_race as bcr
import cv2
import numpy as np
import torch
import warnings
warnings.warn = warn

from loader import DataGenerator
from model import FusionModel, FusionModel_concat, FusionModel_onlyOPT, FusionModel_onlyRGB

def warn(*args, **kwargs):
    pass


def uniform_sampling(video, target_frames=64):
    # get total frames of input video and calculate sampling interval
    len_frames = int(len(video))
    interval = int(np.ceil(len_frames/target_frames))
    # init empty list for sampled video and
    sampled_video = []
    for i in range(0,len_frames,interval):
        sampled_video.append(video[i])
    # calculate numer of padded frames and fix it
    num_pad = target_frames - len(sampled_video)
    padding = []
    if num_pad>0:
        for i in range(-num_pad,0):
            try:
                padding.append(video[i])
            except:
                padding.append(video[0])
        sampled_video += padding
    # get sampled video
    return np.array(sampled_video, dtype=np.float32)


def normalize(data):
    mean = data.mean()
    std = data.std()
    return (data - mean) / std


if __name__ == '__main__':
    device = torch.device('cuda')

    model = FusionModel().to(device)
    model.load_state_dict(torch.load('model_path.pt')) #insert path here.

    file_path ="some_video.mp4" 

    cap = cv2.VideoCapture(file_path)
    # Get number of frames
    len_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    frames = []
    flows = []
    preds = []
    resize = (224, 224)

    prev_frame = None
    for iter in range(0, len_frames-1):
        _, frame = cap.read()
        frame = cv2.resize(frame, resize, interpolation=cv2.INTER_AREA)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = np.reshape(frame, (224, 224, 3))
        frames.append(frame)

        img = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        gray_img = np.reshape(img, (224, 224, 1))
        if prev_frame is None:
            prev_frame = gray_img

        flow = cv2.calcOpticalFlowFarneback(prev_frame, gray_img, None, 0.5, 3, 15, 3, 5, 1.2,
                                            cv2.OPTFLOW_FARNEBACK_GAUSSIAN)
        prev_frame = gray_img
        # subtract the mean in order to eliminate the movement of camera
        flow[..., 0] -= np.mean(flow[..., 0])
        flow[..., 1] -= np.mean(flow[..., 1])
        # normalize each component in optical flow
        flow[..., 0] = cv2.normalize(flow[..., 0], None, 0, 255, cv2.NORM_MINMAX)
        flow[..., 1] = cv2.normalize(flow[..., 1], None, 0, 255, cv2.NORM_MINMAX)

        flows.append(flow)
        result = np.zeros((len(flows), 224, 224, 5))
        result[..., :3] = frames
        result[..., 3:] = flows

        data = np.float32(result)
        # # sampling 64 frames uniformly from the entire video
        data = uniform_sampling(video=data, target_frames=64)
        # normalize rgb images and optical flows, respectively
        data[..., :3] = normalize(data[..., :3])
        data[..., 3:] = normalize(data[..., 3:])

        fr, w, h, ch = data.shape
        data = data.reshape((-1, fr, w, h, ch))
        # pred = model.predict(data)[0]
        pred = model(torch.Tensor(data).to(device))
        # fights.append(pred[0])
        # none.append(pred[1])
        pred = nn.functional.softmax(pred, dim=-1)
        preds.append(pred[0].detach().cpu().numpy())

    cap.release()

    # Bar 
    bcr.bar_chart_race(df=df[:],
                   n_bars = 2,
                   figsize=(4, 4),
                   label_bars=False,
                   sort='desc',
                   #title='Violence detection',
                   fixed_order=['Violence', 'Non-Violence'],
                   orientation='h',
                   fixed_max=True,
                   period_length=int(1000/fps),
                  )