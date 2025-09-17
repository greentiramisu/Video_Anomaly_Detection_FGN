import os
import argparse 
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import torch
import numpy as np

from loader import DataGenerator
from model import FusionModel, FusionModel_concat, FusionModel_onlyOPT, FusionModel_onlyRGB
from preprocess_data import Save2Npy

parser = argparse.ArgumentParser()
parser.add_argument('--src_path', type=str)
parser.add_argument('--tar_path', type=str)
parser.add_argument('--test_path', type=str)
parser.add_argument('--save_checkpoint', type=str)
args=parser.parse_args()


if __name__ == '__main__':
    source_path = args.src_path
    target_path = args.tar_path

    for f2 in ['Fight', 'NonFight']:
        path1 = os.path.join(source_path, f2)
        path2 = os.path.join(target_path, f2)
        Save2Npy(file_dir=path1, save_dir=path2)

    test_path = args.test_path

    test_dataset = DataGenerator(directory=test_path, data_augmentation=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True, num_workers=0)


    model = torch.load(args.save_checkpoint)
    model.eval()

    y_true = []
    y_pred = []
    y_scores = []

    # Viz ROC_Curve
    with torch.no_grad():
        for inputs, labels in test_loader:  # Assuming you have a test_loader
            print(inputs.shape, labels.shape)
            outputs = model(inputs)

            pred_index_test = torch.argmax(outputs.data, dim = 1)
            label_index_test = torch.argmax(labels, dim = 1)

            print(pred_index_test, label_index_test)

            y_true.append(label_index_test.numpy())
            y_pred.append(pred_index_test.numpy())

            y_scores.append(torch.softmax(outputs, dim=1).numpy()[:, 1])  # Assuming binary classification

        # Calculate accuracy
        accuracy = np.mean(np.array(y_true) == np.array(y_pred))
        print(f"Test Accuracy: {accuracy:.3f}")

        # Calculate ROC curve and AUC
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = roc_auc_score(y_true, y_scores)

        # Plot ROC curve
        plt.figure()
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc = 'lower right')
        plt.show()