PS C:\med-scan> python src/train_resnet3d.py --csv data/metadata_balanced_paths.csv --epochs 40 --bs 1 --lr 1e-4 --use_sampler
Training on: cuda
Ep 1/40 | 163.4s | train_loss=0.7529 auc=0.4654 | val_loss=0.7242 auc=0.5616 acc=0.4923
🔥 Saved best model!
Ep 2/40 | 162.5s | train_loss=0.7132 auc=0.5075 | val_loss=1.5724 auc=0.3494 acc=0.4923
Ep 3/40 | 162.3s | train_loss=0.7072 auc=0.5330 | val_loss=0.6975 auc=0.4886 acc=0.5385         
Ep 4/40 | 161.9s | train_loss=0.7113 auc=0.4959 | val_loss=0.6977 auc=0.5341 acc=0.5231         
Ep 5/40 | 162.5s | train_loss=0.6878 auc=0.5761 | val_loss=0.6963 auc=0.6752 acc=0.4923         
🔥 Saved best model!
Ep 6/40 | 162.8s | train_loss=0.6781 auc=0.5991 | val_loss=0.7280 auc=0.4697 acc=0.5077
Ep 7/40 | 162.8s | train_loss=0.6788 auc=0.5987 | val_loss=0.6619 auc=0.6705 acc=0.6000         
Ep 8/40 | 162.9s | train_loss=0.6593 auc=0.6432 | val_loss=0.6913 auc=0.6638 acc=0.6154         
Ep 9/40 | 162.7s | train_loss=0.6202 auc=0.7149 | val_loss=0.6449 auc=0.7027 acc=0.6769         
🔥 Saved best model!
Ep 10/40 | 162.9s | train_loss=0.6396 auc=0.6840 | val_loss=0.6435 auc=0.6818 acc=0.6308
Ep 11/40 | 163.0s | train_loss=0.6340 auc=0.6942 | val_loss=0.6557 auc=0.6799 acc=0.6154        
Ep 12/40 | 162.9s | train_loss=0.6360 auc=0.6861 | val_loss=0.6536 auc=0.6544 acc=0.6462        
Ep 13/40 | 163.0s | train_loss=0.6342 auc=0.6903 | val_loss=0.6296 auc=0.7301 acc=0.6769        
🔥 Saved best model!
Ep 14/40 | 163.0s | train_loss=0.6288 auc=0.7012 | val_loss=0.6645 auc=0.6468 acc=0.6154
Ep 15/40 | 163.2s | train_loss=0.6206 auc=0.7095 | val_loss=0.6615 auc=0.6562 acc=0.6000        
Ep 16/40 | 163.0s | train_loss=0.5800 auc=0.7713 | val_loss=0.7422 auc=0.6534 acc=0.6308        
Ep 17/40 | 163.1s | train_loss=0.5804 auc=0.7660 | val_loss=0.6511 auc=0.6828 acc=0.6462        
Ep 18/40 | 163.1s | train_loss=0.5978 auc=0.7476 | val_loss=0.6750 auc=0.6439 acc=0.6308        
Ep 19/40 | 163.2s | train_loss=0.6015 auc=0.7404 | val_loss=0.6696 auc=0.7008 acc=0.6769        
Ep 20/40 | 163.2s | train_loss=0.5628 auc=0.7963 | val_loss=0.6788 auc=0.6723 acc=0.6615        
Ep 21/40 | 162.9s | train_loss=0.5724 auc=0.7734 | val_loss=0.6391 auc=0.6941 acc=0.6462        
Ep 22/40 | 163.1s | train_loss=0.5755 auc=0.7771 | val_loss=0.6324 auc=0.7216 acc=0.6462        
Ep 23/40 | 163.1s | train_loss=0.5415 auc=0.8118 | val_loss=0.6552 auc=0.7017 acc=0.6769        
Ep 24/40 | 163.3s | train_loss=0.5249 auc=0.8298 | val_loss=0.7007 auc=0.6184 acc=0.5846        
Ep 25/40 | 163.3s | train_loss=0.5615 auc=0.7859 | val_loss=0.6395 auc=0.7055 acc=0.6615        
Ep 26/40 | 163.1s | train_loss=0.5799 auc=0.7564 | val_loss=0.6646 auc=0.6771 acc=0.6462        
Ep 27/40 | 163.2s | train_loss=0.5307 auc=0.8235 | val_loss=0.6487 auc=0.6705 acc=0.5846        
Ep 28/40 | 163.2s | train_loss=0.5696 auc=0.7677 | val_loss=0.6483 auc=0.7027 acc=0.6462        
Ep 29/40 | 163.1s | train_loss=0.5548 auc=0.7996 | val_loss=0.6591 auc=0.6600 acc=0.6462        
Ep 30/40 | 163.2s | train_loss=0.5836 auc=0.7602 | val_loss=0.6377 auc=0.6941 acc=0.6308        
Ep 31/40 | 163.0s | train_loss=0.5466 auc=0.8055 | val_loss=0.6613 auc=0.6837 acc=0.6308        
Ep 32/40 | 162.9s | train_loss=0.5822 auc=0.7594 | val_loss=0.6571 auc=0.6780 acc=0.6462        
Ep 33/40 | 163.1s | train_loss=0.5464 auc=0.8054 | val_loss=0.6258 auc=0.7140 acc=0.6154        
Ep 34/40 | 163.0s | train_loss=0.5711 auc=0.7733 | val_loss=0.6849 auc=0.6562 acc=0.6000        
Ep 35/40 | 163.0s | train_loss=0.5594 auc=0.7896 | val_loss=0.6655 auc=0.6506 acc=0.6462        
Ep 36/40 | 163.1s | train_loss=0.5647 auc=0.7884 | val_loss=0.6225 auc=0.7301 acc=0.6769        
Ep 37/40 | 163.2s | train_loss=0.5687 auc=0.7777 | val_loss=0.6576 auc=0.6648 acc=0.6308        
Ep 38/40 | 162.9s | train_loss=0.5952 auc=0.7379 | val_loss=0.6781 auc=0.6572 acc=0.6154        
Ep 39/40 | 163.0s | train_loss=0.5370 auc=0.8171 | val_loss=0.6481 auc=0.6913 acc=0.6308        
Ep 40/40 | 163.1s | train_loss=0.5624 auc=0.7838 | val_loss=0.6699 auc=0.6515 acc=0.6000        

Loading best model...

=========== TEST RESULTS ===========
Loss: 0.6723594557155262
AUC : 0.6390013495276652
ACC : 0.6753246753246753
====================================
Run finished: experiments_resnet3d\run_20251208_132611