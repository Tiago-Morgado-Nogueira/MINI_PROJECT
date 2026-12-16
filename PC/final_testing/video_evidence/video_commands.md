# Commands for the video recording

Open a single PowerShell window. Paste and run one command at a time, in the order shown, and wait for each test to finish before continuing. The commands assume the repository is located at `C:\vitis\MINI_PROJECT` and the board is connected to `COM10`.

## 1. Prepare the session

Go to the test folder:

```powershell
Set-Location 'C:\vitis\MINI_PROJECT\PC\final_testing'
```

Create folders for the video results:

```powershell
New-Item -ItemType Directory -Force -Path '.\video_evidence\live', '.\video_evidence\replay', '.\video_evidence\system', '.\video_evidence\dfx', '.\video_evidence\figures' | Out-Null
```

## 2. (Optional) Repeat the software analysis

Train the models again and save the results in a separate folder. This **does not update the board bitstreams**; you can skip this step for the hardware demonstration.

```powershell
python ..\..\Training\train_models.py --data ..\..\dataset --out .\video_evidence\training
```

Analyze the filters and save the generated files:

```powershell
python ..\..\Training\filter_design.py --data ..\..\dataset --out .\video_evidence\filter_analysis --c-out .\video_evidence\filter_analysis\generated
```

## 3. Generate the IIR replay set

Use the already-exported models, which correspond to the current IIR bitstreams:

```powershell
python ..\..\Training\make_replay_set.py --data ..\..\dataset --results ..\..\Training\results\models --cond iir --out .\video_evidence\replay\replay_set_iir.npz
```

## 4. Replay on the hardware

Load the CNN and SNN bitstreams and test the validation and test windows:

```powershell
python .\replay_eval.py --port COM10 --set .\video_evidence\replay\replay_set_iir.npz --models cnn snn --repeat 1 --bitstreams .\bitstreams\cnn_partial.bin .\bitstreams\snn_partial.bin --out .\video_evidence\replay
```

If you restart the board, run this command again to load the bitstreams.

## 5. Live demonstration

Start the demonstration with the CNN model and IIR filter:

```powershell
python .\live_demo.py --port COM10 --model cnn --filter iir --out .\video_evidence\live
```

During the demonstration, press `Enter` to start the countdown, type `snn` or `cnn` to switch models, and type `q` to quit. To display the signals in real time, add `--plot` to the end of the command.

## 6. System tests

Run the acquisition, stall, filter, and prediction-rate tests:

```powershell
python .\system_tests.py --port COM10 --model snn --seconds 20 --out .\video_evidence\system
```

This may take more than a minute. Wait for it to finish before using the COM port for another test.

## 7. DFX test

Run five CNN → SNN → CNN cycles (ten switches in total), checking twenty inferences per switch:

```powershell
python .\dfx_test.py --port COM10 --set .\video_evidence\replay\replay_set_iir.npz --cycles 5 --n-check 20 --out .\video_evidence\dfx
```

If you restarted the board after the replay, run the command from step 4 again before this test.

## 8. Review and organize the results

Display the generated reports:

```powershell
Get-Content .\video_evidence\replay\board_replay.md
```

```powershell
Get-Content .\video_evidence\system\system_tests.md
```

```powershell
Get-Content .\video_evidence\dfx\dfx_test.md
```

List the saved files:

```powershell
Get-ChildItem .\video_evidence -Recurse -File | Select-Object FullName, Length
```

Copy the existing figures after confirming that they match the results you plan to present:

```powershell
Copy-Item .\results_board\report_figures\*.png .\video_evidence\figures -Force
```

```powershell
Copy-Item ..\..\Training\results\filters\fig_*.png .\video_evidence\figures -Force
```

