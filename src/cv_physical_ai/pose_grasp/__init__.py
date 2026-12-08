"""프로젝트 A: RGB-D 6D 포즈 + 파지 포즈 → MuJoCo 파지 검증.

1주차 범위: 장면 만들기(scene), RGB-D 렌더링과 정답 기록(render, dataset).
좌표 규칙: 길이는 m, 각도는 rad, 카메라 좌표계는 OpenCV(x 오른쪽, y 아래, z 앞).
변환 행렬은 T_a_b (4x4, b 좌표계의 점을 a 좌표계로 옮김)로 쓴다.
"""
