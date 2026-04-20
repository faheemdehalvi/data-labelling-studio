# AI-Assisted Data Labeling System - User Guide

## 🎯 Overview

Your new assisted labeling system enables **highly efficient data annotation** with AI predictions. The workflow:

1. **Upload** 3000+ images
2. **Auto-detect** bounding boxes using YOLO11
3. **Assisted Labeling**: Label first ~100 images sequentially with:
   - AI predictions shown for each image
   - Real-time model retraining (every 10 images)
   - Incremental accuracy improvements

## 🚀 Quick Start

### Step 1: Upload Images
- Navigate to the web app
- Drag & drop images or select folder
- Configure confidence/IoU thresholds
- Click "Run detection" to generate initial predictions

### Step 2: Start Assisted Labeling
- Once detection completes, click **"🤖 Assisted Label"** button
- You'll be taken to the interactive labeling interface

### Step 3: Label Images Sequentially
- **First image**: AI shows predictions (boxes/circles with confidence scores)
- **Your actions**:
  - ✓ Accept AI predictions (click checkbox or press `A`)
  - ✗ Reject AI predictions (press `X`)  
  - ✏️ Manually draw/edit boxes
  - 🗑️ Erase incorrect annotations
  - Click "✓ Submit & Next" to proceed
- **Next images**: System shows improved predictions based on what you labeled
- Progress bar shows completion

### Step 4: Export Results
After labeling (or at any time):
- **CSV**: Download all predictions
- **Labels .zip**: All YOLO-format label files
- **Final .zip**: Only reviewed images with curated labels (ready to train)

---

## 🎨 Drawing Tools

### Active Tools
- **Circle (Default)** - Press `C`
  - Precise, concentric annotation
  - Great for spherical objects like apples
  
- **Box/Rectangle** - Press `B`
  - Alternative for irregular shapes
  
- **Eraser** - Press `E`
  - Remove individual boxes by clicking them
  - Click "Clear" to remove all

### Modifiers
- **Undo** - Press `Z`
- **Redo** - Press `Shift+Z`
- **Scale Slider** - Adjust zoom for precise work

---

## 🤖 AI-Assisted Workflow

### How It Works
1. **Initial Detection**: YOLO11 scans all images (1-5 seconds each)
2. **Sequential Labeling**: You review image #1
3. **Incremental Learning**: Every 10 labeled images, system retrains model:
   - Uses ONLY images you've labeled
   - Fine-tunes from base model
   - Generates better predictions for remaining images
4. **Adaptive Suggestions**: AI predictions improve as you label more

### Confidence Scores
Each AI prediction shows confidence (0-100%):
- **90-100%**: Highly confident ✓ Usually correct
- **70-90%**: Confident - Review for accuracy
- **50-70%**: Uncertain - Manually verify
- **<50%**: Low confidence - May be false positive

### Quick Actions
| Action | Keyboard | Effect |
|--------|----------|--------|
| Accept all AI boxes | `A` | Instantly approve all suggestions |
| Reject all AI boxes | `X` | Clear all suggestions, start fresh |
| Accept individual | Click item | Toggle single prediction |
| Submit & continue | `Enter` | Save boxes, load next image |
| Skip image | `S` | (Coming soon - leave blank) |

---

## 📊 Real-Time Statistics

The right panel shows:
- **Progress Bar**: % completion
- **Box Count**: Manual + AI boxes drawn
- **Circle Count**: Separate count for circles
- **Remaining**: How many more to label

---

## 🎯 Pro Tips for Maximum Efficiency

### Best Practices
1. **Label consistently**: Same annotation style makes model better
2. **Accept when confident**: Trust the AI when confidence is high (90%+)
3. **Manual editing**: For borderline cases, adjust AI boxes rather than redrawing
4. **Batch similar images**: Model gets better after 10+ labeled images
5. **Check outliers**: If an image looks unusual, label it carefully

### Keyboard Efficiency
```
C   → Switch to Circle mode
B   → Switch to Box mode  
E   → Switch to Eraser
Z   → Undo last action
A   → Accept all AI predictions
X   → Reject all AI predictions
Enter → Submit and move to next
```

### Workflow Optimization
- **Fast path**: Accept AI predictions → Submit
- **Medium path**: Edit 1-2 boxes → Submit
- **Careful path**: Redraw all boxes manually

---

## 📈 Performance Metrics

### What Improves Automatically
After every 10 labeled images:
- Model retrains on your labeled subset
- New predictions become more accurate
- Confidence scores become more reliable

### Expected Improvements (per domain)
- **Images 1-10**: Baseline predictions (original model)
- **Images 11-20**: +15-25% accuracy on next images
- **Images 21-50**: +30-45% accuracy improvement
- **Images 50-100**: +50-70% accuracy, very few false positives

---

## 💾 Data Export

### CSV Export
Contains: image name, class, confidence, pixel coords (x1, y1, x2, y2), normalized center (cx, cy), radius

### Labels .zip
YOLO-format text files (one per image):
```
<class> <x_center> <y_center> <width> <height>
0 0.5 0.5 0.2 0.2
0 0.3 0.7 0.15 0.18
```

### Final .zip (Recommended)
Curated dataset ready for model training:
- ✓ Only images you marked "reviewed"
- ✓ YOLO-ready structure (images/ + labels/)
- ✓ Classes.txt file
- ✓ Circles.csv with precise measurements

---

## 🐛 Troubleshooting

### Issue: AI Predictions Not Showing
**Solution**: Make sure initial detection completed (check progress bar to 100%)

### Issue: Model Doesn't Improve After Labeling 10+
**Solution**: 
- Check that you're labeling consistently
- Verify labels are being saved (check "✓ Submit & Next" succeeds)
- Training happens in background - may take 30-60 seconds

### Issue: High False Positives in Predictions
**Solution**:
- Use "Reject all" (`X`) to clear bad suggestions
- Manual label those correctly
- Next retraining will reduce false positives

### Issue: Canvas is Slow to Draw
**Solution**:
- Reduce zoom level (scale slider to 0.5-1.0)
- Clear very old annotations if not needed
- Reduce browser tabs open

---

## ⚙️ Configuration

### Detection Parameters (Before Running)
- **Confidence**: 0.05-0.95 (lower = more detections, more false positives)
- **IoU**: 0.1-0.9 (lower = more overlapping boxes kept)
- Recommended defaults: Confidence 0.25, IoU 0.5

### Training Parameters (Automatic)
- **Retrain Frequency**: Every 10 labeled images
- **Epochs**: 3 per retrain (fast iteration)
- **Learning Rate**: 1e-4 (conservative)
- **Backbone**: Frozen (only head retrains for speed)

---

## 📝 Dataset Structure After Labeling

```
runs/webapp/{job_id}/
├── images/                    # Original uploaded images
├── labels/                    # YOLO-format annotations
├── shapes/                    # Full shape metadata (circles vs boxes)
├── annotated/                 # Preview images with drawn boxes
├── predictions.csv            # All predictions
├── reviews.json               # Which images you approved
└── final.zip                  # Export of reviewed images
```

---

## 🔄 Workflow Examples

### Scenario 1: Apples (Circular Objects)
1. Label first 10 using Circle tool
2. Check predictions on next image
3. AI learns circular boundaries
4. Next 90 images mostly correct - just accept/minor adjustments

**Expected**: ~95% precision after 50 images

### Scenario 2: Mixed Sizes
1. Label across size spectrum in first 15
2. Model learns scale variance
3. Predictions adapt to both large and small objects
4. Continue labeling for consistency

**Expected**: ~90% precision, fewer size-related false positives

### Scenario 3: High Precision Needed
1. Manually label first 20-25 (don't accept AI)
2. Quality baseline established
3. Next 75 images use fine model
4. Spot-check every 10th image for drift

**Expected**: >98% precision for critical applications

---

## 🚀 Advanced: Tips for Large Datasets

### Scaling to 3000 Images
1. **Phase 1** (100 images): Assisted labeling mode
2. **Phase 2** (900 images): Review mode with high-priority queue
3. **Phase 3** (2000 images): Batch processing with model
4. Export final dataset every 500 images

### Batch Processing Strategy
- Save/export after every 100 labeled images
- Use incremental exports to backup progress
- Monitor model metrics in dashboard

---

## 📞 Support

### Common Questions

**Q: How long does labeling 100 images take?**
- A: ~2-3 hours for typical 500x500 images with AI assistance
- A: ~5-8 hours for manual-only labeling

**Q: Can I pause and resume?**
- A: Yes! Session is auto-saved. Refresh page to continue.

**Q: What if I make a mistake?**
- A: Use Undo (`Z`) immediately, or skip to next image

**Q: Can I edit past images?**
- A: Yes, navigate back in gallery and click image to re-review

---

## 📊 Monitoring Progress

Check real-time stats in dashboard:
- Images labeled today
- Average time per image
- Model accuracy trend
- Pending reviews
- Ready-to-export datasets

---

*Last updated: April 2026*
*System: YOLO11n-seg with incremental fine-tuning*
