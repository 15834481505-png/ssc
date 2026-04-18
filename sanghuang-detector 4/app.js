class SanghuangDetector {
    constructor() {
        this.model = null;
        this.isModelLoaded = false;
        this.currentImage = null;
        this.currentImgSize = 640;
        this.init();
    }

    async init() {
        this.bindEvents();
        await this.loadModel();
    }

    bindEvents() {
        const uploadArea = document.getElementById('uploadArea');
        const fileInput = document.getElementById('fileInput');
        const detectBtn = document.getElementById('detectBtn');
        const exportBtn = document.getElementById('exportBtn');
        const confidenceSlider = document.getElementById('confidence');
        const confidenceValue = document.getElementById('confidenceValue');
        const confidenceDisplay = document.getElementById('confidenceDisplay');

        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });

        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });

        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            if (e.dataTransfer.files.length > 0) {
                this.handleFileUpload(e.dataTransfer.files[0]);
            }
        });

        uploadArea.addEventListener('click', () => {
            fileInput.click();
        });

        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                this.handleFileUpload(e.target.files[0]);
            }
        });

        detectBtn.addEventListener('click', () => this.detect());
        exportBtn.addEventListener('click', () => this.exportResults());

        confidenceSlider.addEventListener('input', () => {
            const value = (confidenceSlider.value / 100).toFixed(2);
            confidenceValue.textContent = value;
            confidenceDisplay.textContent = value;
        });

        this.initResizeFunctionality();
    }

    async loadModel() {
        const loadingOverlay = document.getElementById('loadingOverlay');
        const loadingText = document.querySelector('.loading-text');
        const loadingHint = document.querySelector('.loading-hint');
        
        loadingOverlay.style.display = 'flex';
        loadingText.textContent = '模型加载中...';
        loadingHint.style.display = 'block';

        try {
            this.model = await this.loadModelWithRetry('model/model_int8.onnx', 3);
            this.isModelLoaded = true;
            console.log('模型加载成功');
        } catch (error) {
            console.error('模型加载失败:', error);
            loadingText.textContent = '模型加载失败';
            loadingHint.textContent = '请检查网络连接或刷新页面';
            alert('模型加载失败，请检查网络连接或刷新页面');
        } finally {
            loadingOverlay.style.display = 'none';
        }
    }

    async loadModelWithRetry(modelPath, maxRetries) {
        for (let attempt = 1; attempt <= maxRetries; attempt++) {
            try {
                console.log(`尝试加载模型 (${attempt}/${maxRetries})...`);
                return await ort.InferenceSession.create(modelPath);
            } catch (error) {
                console.warn(`加载尝试 ${attempt} 失败:`, error);
                if (attempt < maxRetries) {
                    await new Promise(resolve => setTimeout(resolve, 2000));
                } else {
                    throw error;
                }
            }
        }
    }

    handleFileUpload(file) {
        const reader = new FileReader();
        reader.onload = (e) => {
            const image = new Image();
            image.onload = () => {
                this.currentImage = image;
                const uploadPreview = document.getElementById('uploadPreview');
                uploadPreview.innerHTML = `
                    <div class="preview-info">
                        <img src="${e.target.result}" alt="上传预览" style="max-width: 100%; height: auto;">
                        <div class="preview-text">${file.name}</div>
                        <div class="preview-dimensions">${image.width}x${image.height}</div>
                    </div>
                `;
            };
            image.src = e.target.result;
        };
        reader.readAsDataURL(file);
    }

    async detect() {
        if (!this.currentImage) {
            alert('请先上传图片');
            return;
        }

        if (!this.isModelLoaded) {
            alert('模型尚未加载完成，请稍后重试');
            return;
        }

        const loadingOverlay = document.getElementById('loadingOverlay');
        const loadingText = document.querySelector('.loading-text');
        const loadingHint = document.querySelector('.loading-hint');
        
        loadingOverlay.style.display = 'flex';
        loadingText.textContent = '检测中...';
        loadingHint.style.display = 'none';

        try {
            const inputTensor = await this.preprocessImage(this.currentImage);
            const results = await this.runInference(inputTensor);
            const detections = this.postprocessResults(results);
            await this.drawResults(this.currentImage, detections);
        } catch (error) {
            console.error('检测失败:', error);
            alert('检测失败，请重试');
        } finally {
            loadingOverlay.style.display = 'none';
        }
    }

    async preprocessImage(image) {
        // 模型是 640x640 训练的，强制用 640
        const img_size = 640;
        this.currentImgSize = img_size;
        
        const canvas = document.createElement('canvas');
        const ctx = canvas.getContext('2d');
        canvas.width = img_size;
        canvas.height = img_size;

        const aspectRatio = image.width / image.height;
        let newWidth, newHeight;
        if (aspectRatio > 1) {
            newWidth = img_size;
            newHeight = img_size / aspectRatio;
        } else {
            newHeight = img_size;
            newWidth = img_size * aspectRatio;
        }

        const padX = (img_size - newWidth) / 2;
        const padY = (img_size - newHeight) / 2;

        // 保存预处理参数，供 drawResults 用
        this.padX = padX;
        this.padY = padY;
        this.scale = newWidth / image.width;

        ctx.fillStyle = '#000';
        ctx.fillRect(0, 0, img_size, img_size);
        ctx.drawImage(image, padX, padY, newWidth, newHeight);

        const imageData = ctx.getImageData(0, 0, img_size, img_size);
        const data = imageData.data;
        
        // ★★★ 关键修复：CHW 格式（所有R → 所有G → 所有B）
        const inputData = new Float32Array(3 * img_size * img_size);
        const pixelCount = img_size * img_size;
        for (let i = 0, p = 0; i < data.length; i += 4, p++) {
            inputData[p] = data[i] / 255.0;                       // R 通道
            inputData[p + pixelCount] = data[i + 1] / 255.0;      // G 通道
            inputData[p + 2 * pixelCount] = data[i + 2] / 255.0;  // B 通道
        }

        return new ort.Tensor('float32', inputData, [1, 3, img_size, img_size]);
    }

    async runInference(inputTensor) {
        const inputs = { input: inputTensor };
        const results = await this.model.run(inputs);
        return results;
    }

    postprocessResults(results) {
        let output, outputShape;
        if (results['output0']) {
            output = results['output0'].data;
            outputShape = results['output0'].dims;
        } else {
            const firstKey = Object.keys(results)[0];
            output = results[firstKey].data;
            outputShape = results[firstKey].dims;
        }
        
        console.log('模型输出形状:', outputShape);
        // YOLOv8 格式: [1, 5, 8400]
        //   5 = [cx, cy, w, h, class_score]
        //   数据按通道排列: [全部cx..., 全部cy..., 全部w..., 全部h..., 全部score...]
        
        const numDetections = outputShape[2];  // 8400
        const confidenceThreshold = parseFloat(document.getElementById('confidence').value) / 100;
        
        const detections = [];
        
        for (let i = 0; i < numDetections; i++) {
            const score = output[4 * numDetections + i];  // 类别分数（已 sigmoid）
            
            if (score < confidenceThreshold) continue;
            
            const cx = output[0 * numDetections + i];
            const cy = output[1 * numDetections + i];
            const w  = output[2 * numDetections + i];
            const h  = output[3 * numDetections + i];
            
            // xywh (中心点+宽高) → xyxy
            const x1 = cx - w / 2;
            const y1 = cy - h / 2;
            const x2 = cx + w / 2;
            const y2 = cy + h / 2;
            
            detections.push({ x1, y1, x2, y2, confidence: score, classId: 0 });
        }
        
        console.log(`阈值(${confidenceThreshold})筛选后: ${detections.length} 个候选框`);
        
        // NMS 去重
        const nmsResults = this.applyNMS(detections, 0.45);
        console.log(`NMS后最终: ${nmsResults.length} 个检测框`);
        
        return nmsResults;
    }

    // 新增：NMS 非极大值抑制
    applyNMS(detections, iouThreshold) {
        detections.sort((a, b) => b.confidence - a.confidence);
        const keep = [];
        const suppressed = new Array(detections.length).fill(false);
        
        for (let i = 0; i < detections.length; i++) {
            if (suppressed[i]) continue;
            keep.push(detections[i]);
            for (let j = i + 1; j < detections.length; j++) {
                if (suppressed[j]) continue;
                if (this.computeIOU(detections[i], detections[j]) > iouThreshold) {
                    suppressed[j] = true;
                }
            }
        }
        return keep;
    }

    // 新增：计算 IOU
    computeIOU(a, b) {
        const x1 = Math.max(a.x1, b.x1);
        const y1 = Math.max(a.y1, b.y1);
        const x2 = Math.min(a.x2, b.x2);
        const y2 = Math.min(a.y2, b.y2);
        const interArea = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
        const aArea = (a.x2 - a.x1) * (a.y2 - a.y1);
        const bArea = (b.x2 - b.x1) * (b.y2 - b.y1);
        return interArea / (aArea + bArea - interArea + 1e-7);
    }

    async drawResults(originalImage, detections) {
        console.log('drawResults 被调用, 检测数:', detections.length);
        
        const canvas = document.createElement('canvas');
        const ctx = canvas.getContext('2d');
        canvas.width = originalImage.naturalWidth || originalImage.width;
        canvas.height = originalImage.naturalHeight || originalImage.height;
        ctx.drawImage(originalImage, 0, 0, canvas.width, canvas.height);

        detections.forEach((det, idx) => {
            // 模型坐标系 → 原图坐标系
            // 模型坐标 - 填充 = 缩放后坐标，再 / 缩放比 = 原图坐标
            const x1 = (det.x1 - this.padX) / this.scale;
            const y1 = (det.y1 - this.padY) / this.scale;
            const x2 = (det.x2 - this.padX) / this.scale;
            const y2 = (det.y2 - this.padY) / this.scale;
            
            const validX1 = Math.max(0, Math.min(x1, canvas.width));
            const validY1 = Math.max(0, Math.min(y1, canvas.height));
            const validX2 = Math.max(0, Math.min(x2, canvas.width));
            const validY2 = Math.max(0, Math.min(y2, canvas.height));
            const boxW = validX2 - validX1;
            const boxH = validY2 - validY1;
            
            console.log(`框${idx}: (${validX1.toFixed(0)},${validY1.toFixed(0)}) ${boxW.toFixed(0)}x${boxH.toFixed(0)} conf=${det.confidence.toFixed(3)}`);
            
            if (boxW <= 0 || boxH <= 0) return;

            const lineWidth = Math.max(2, canvas.width / 400);
            ctx.strokeStyle = '#165DFF';
            ctx.lineWidth = lineWidth;
            ctx.strokeRect(validX1, validY1, boxW, boxH);

            const fontSize = Math.max(14, canvas.width / 50);
            const label = `桑黄 ${det.confidence.toFixed(2)}`;
            ctx.font = `bold ${fontSize}px -apple-system, "Segoe UI", sans-serif`;
            const textWidth = ctx.measureText(label).width;
            const textHeight = fontSize + 8;
            
            ctx.fillStyle = '#165DFF';
            ctx.fillRect(validX1, validY1 - textHeight, textWidth + 12, textHeight);
            ctx.fillStyle = '#ffffff';
            ctx.fillText(label, validX1 + 6, validY1 - 4);
        });

        this.resultCanvas = canvas;
        const resultImage = document.getElementById('resultImage');
        resultImage.innerHTML = `<img src="${canvas.toDataURL()}" alt="检测结果" style="max-width: 100%; height: auto; display: block;">`;
    }

    exportResults() {
        if (!this.resultCanvas) {
            alert('没有可导出的结果');
            return;
        }

        const link = document.createElement('a');
        link.download = `sanghuang_detection_${Date.now()}.png`;
        link.href = this.resultCanvas.toDataURL('image/png');
        link.click();
    }

    initResizeFunctionality() {
        const resizeUploadArea = document.getElementById('resizeUploadArea');
        const resizeFileInput = document.getElementById('resizeFileInput');
        const resizeBtn = document.getElementById('resizeBtn');
        const resizeDownloadBtn = document.getElementById('resizeDownloadBtn');
        const resizeTargetSize = document.getElementById('resizeTargetSize');
        const resizePreview = document.getElementById('resizePreview');

        this.resizeImageToProcess = null;
        this.resizeFileName = '';
        this.resizedImage = null;
        this.resizeTargetSize = resizeTargetSize;
        this.resizePreview = resizePreview;

        resizeUploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            resizeUploadArea.classList.add('dragover');
        });

        resizeUploadArea.addEventListener('dragleave', () => {
            resizeUploadArea.classList.remove('dragover');
        });

        resizeUploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            resizeUploadArea.classList.remove('dragover');
            if (e.dataTransfer.files.length > 0) {
                this.handleResizeFileUpload(e.dataTransfer.files[0]);
            }
        });

        resizeUploadArea.addEventListener('click', () => {
            resizeFileInput.click();
        });

        resizeFileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                this.handleResizeFileUpload(e.target.files[0]);
            }
        });

        resizeBtn.addEventListener('click', () => this.resizeImage());
        resizeDownloadBtn.addEventListener('click', () => this.downloadResizedImage());
    }

    handleResizeFileUpload(file) {
        this.resizeFileName = file.name;
        const reader = new FileReader();
        reader.onload = (e) => {
            const image = new Image();
            image.onload = () => {
                this.resizeImageToProcess = image;
                this.resizePreview.innerHTML = `
                    <div class="preview-info">
                        <img src="${e.target.result}" alt="上传预览" style="max-width: 100%; height: auto;">
                        <div class="preview-text">${file.name}</div>
                        <div class="preview-dimensions">${image.width}x${image.height}</div>
                        <div class="preview-status">就绪</div>
                    </div>
                `;
            };
            image.src = e.target.result;
        };
        reader.readAsDataURL(file);
    }

    resizeImage() {
        if (!this.resizeImageToProcess) {
            alert('请先上传图片');
            return;
        }

        const targetSize = parseInt(this.resizeTargetSize.value);
        const canvas = document.createElement('canvas');
        const ctx = canvas.getContext('2d');
        canvas.width = targetSize;
        canvas.height = targetSize;

        const img = this.resizeImageToProcess;
        const aspectRatio = img.width / img.height;
        let newWidth, newHeight;
        if (aspectRatio > 1) {
            newWidth = targetSize;
            newHeight = targetSize / aspectRatio;
        } else {
            newHeight = targetSize;
            newWidth = targetSize * aspectRatio;
        }

        const x = (targetSize - newWidth) / 2;
        const y = (targetSize - newHeight) / 2;

        ctx.fillStyle = '#000';
        ctx.fillRect(0, 0, targetSize, targetSize);
        ctx.drawImage(img, x, y, newWidth, newHeight);

        this.resizedImage = canvas;

        this.resizePreview.innerHTML = `
            <div class="preview-info">
                <img src="${canvas.toDataURL()}" alt="调整后" style="max-width: 100%; height: auto;">
                <div class="preview-text">${this.resizeFileName}</div>
                <div class="preview-dimensions">${targetSize}x${targetSize}</div>
                <div class="preview-status">✓ 转换完成</div>
            </div>
        `;
    }

    downloadResizedImage() {
        if (!this.resizedImage) {
            alert('请先转换图片');
            return;
        }

        const link = document.createElement('a');
        const fileName = this.resizeFileName.replace(/\.[^/.]+$/, "");
        link.download = `${fileName}_${this.resizeTargetSize.value}x${this.resizeTargetSize.value}.png`;
        link.href = this.resizedImage.toDataURL('image/png');
        link.click();
    }
}

window.addEventListener('DOMContentLoaded', () => {
    new SanghuangDetector();
});