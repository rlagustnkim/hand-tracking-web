import {
    HandLandmarker,
    FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/vision_bundle.mjs";

const video = document.getElementById("webcam");
const canvasElement = document.getElementById("output_canvas");
const canvasCtx = canvasElement.getContext("2d");
const enableWebcamButton = document.getElementById("webcamButton");

let handLandmarker = undefined;
let webcamRunning = false;
let lastVideoTime = -1;

// 1. MediaPipe 모델 로드
async function initializeHandLandmarker() {
    const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
    );
    
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
            delegate: "CPU" // 안드로이드 크롬 호환성을 위해 CPU 모드로 변경
        },
        runningMode: "VIDEO",
        numHands: 2, // 감지할 최대 손 개수
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5
    });
    
    enableWebcamButton.querySelector("span").innerText = "카메라 켜기";
    enableWebcamButton.disabled = false;
}

initializeHandLandmarker();

// 2. 권한 확인 및 이벤트 연결
function hasGetUserMedia() {
    return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
}

if (!hasGetUserMedia()) {
    console.warn("이 브라우저에서는 카메라 접근을 지원하지 않습니다.");
    enableWebcamButton.querySelector("span").innerText = "카메라 지원 안됨";
    enableWebcamButton.disabled = true;
} else {
    enableWebcamButton.addEventListener("click", toggleWebcam);
}

async function toggleWebcam() {
    if (!handLandmarker) return;

    if (webcamRunning) {
        // 웹캠 끄기
        webcamRunning = false;
        enableWebcamButton.querySelector("span").innerText = "카메라 켜기";
        enableWebcamButton.classList.remove("active");
        
        const stream = video.srcObject;
        if (stream) {
            const tracks = stream.getTracks();
            tracks.forEach(track => track.stop());
        }
        video.srcObject = null;
        canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
    } else {
        // 웹캠 켜기
        webcamRunning = true;
        enableWebcamButton.querySelector("span").innerText = "카메라 끄기";
        enableWebcamButton.classList.add("active");

        const constraints = {
            video: {
                facingMode: "user" // 전면 카메라 (셀카 모드) 우선
            }
        };

        try {
            const stream = await navigator.mediaDevices.getUserMedia(constraints);
            video.srcObject = stream;
            // 스마트폰 브라우저 오류 방지를 위해 명시적으로 비디오 실행
            await video.play(); 
            video.addEventListener("loadeddata", predictWebcam);
        } catch (err) {
            console.error("카메라 에러:", err);
            alert("카메라 권한이 필요합니다!\n모바일에서는 HTTPS 환경이나 로컬 환경에서만 작동합니다.");
            webcamRunning = false;
            enableWebcamButton.querySelector('span').innerText = "카메라 켜기";
            enableWebcamButton.classList.remove("active");
        }
    }
}

// 3. 랜드마크 뼈대 연결선 규칙
const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]
];

// 4. 실시간 트래킹 루프
async function predictWebcam() {
    if (!webcamRunning) return;

    // 모바일에서 아직 카메라 해상도를 불러오지 못한 경우 대기
    if (video.videoWidth === 0 || video.videoHeight === 0) {
        window.requestAnimationFrame(predictWebcam);
        return;
    }

    // 캔버스 크기를 비디오 원본 비율에 맞춤 (매 프레임 캔버스 크기를 다시 설정하면 모바일 화면에서 그래픽이 증발하는 버그가 발생함!)
    if (canvasElement.width !== video.videoWidth || canvasElement.height !== video.videoHeight) {
        canvasElement.width = video.videoWidth;
        canvasElement.height = video.videoHeight;
    }

    let startTimeMs = performance.now();
    
    // 프레임에 변화가 있을 때만 모델 실행 (오버헤드 방지)
    if (lastVideoTime !== video.currentTime) {
        lastVideoTime = video.currentTime;
        
        const results = await handLandmarker.detectForVideo(video, startTimeMs);
        
        canvasCtx.save();
        canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);

        // 결과(랜드마크)가 있으면 화면에 그리기
        if (results.landmarks && results.landmarks.length > 0) {
            for (const landmarks of results.landmarks) {
                // 1. 관절을 이어주는 선(뼈대)을 제일 먼저 그리기 (형광 레이저 느낌)
                canvasCtx.strokeStyle = "#00ff00"; // 눈에 띄는 형광 녹색
                canvasCtx.lineWidth = 6;           // 두꺼운 뼈대
                canvasCtx.lineCap = "round";
                canvasCtx.lineJoin = "round";

                for (const connection of HAND_CONNECTIONS) {
                    const idx1 = connection[0];
                    const idx2 = connection[1];
                    const start = landmarks[idx1];
                    const end = landmarks[idx2];
                    
                    if (!start || !end) continue;
                    
                    canvasCtx.beginPath();
                    canvasCtx.moveTo(start.x * canvasElement.width, start.y * canvasElement.height);
                    canvasCtx.lineTo(end.x * canvasElement.width, end.y * canvasElement.height);
                    canvasCtx.stroke();
                }

                // 2. 각 관절 위치마다 큰 노드(점) 그리기
                for (let i = 0; i < landmarks.length; i++) {
                    const landmark = landmarks[i];
                    const x = landmark.x * canvasElement.width;
                    const y = landmark.y * canvasElement.height;
                    
                    canvasCtx.beginPath();
                    canvasCtx.arc(x, y, 8, 0, 2 * Math.PI); // 크기 8의 큰 노드
                    canvasCtx.fillStyle = "#ff0000"; // 빨간 노드
                    canvasCtx.fill();

                    // 노드에 흰색 두꺼운 테두리 넣어서 돋보이게
                    canvasCtx.lineWidth = 3;
                    canvasCtx.strokeStyle = "#ffffff";
                    canvasCtx.stroke();
                }
            }
        }
        canvasCtx.restore();
    }

    // 다음 렌더링 프레임에 다시 호출
    if (webcamRunning) {
        window.requestAnimationFrame(predictWebcam);
    }
}
