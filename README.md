<div align="center">

# Face Mesh Detection
**Face Mesh Detection with MediaPipe (468 Face Landmarks)**

[![GitHub](https://img.shields.io/badge/GitHub-Prathmesh--rcb-181717?style=flat&logo=github)](https://github.com/Prathmesh-rcb)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Prathmesh%20Mante-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/prathmesh-mante-4b214b335)
![Python](https://img.shields.io/badge/Python-100%25-3776AB?style=flat&logo=python&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Face%20Mesh-0097A7?style=flat)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=flat&logo=opencv&logoColor=white)
![Last Modified](https://img.shields.io/badge/last%20modified-december%202026-brightgreen?style=flat)

</div>

MediaPipe Face Mesh is a face geometry solution that estimates 468 3D face landmarks in real-time even on mobile devices. It employs machine learning (ML) to infer the 3D surface geometry, requiring only a single camera input without the need for a dedicated depth sensor. Utilizing lightweight model architectures together with GPU acceleration throughout the pipeline, the solution delivers real-time performance critical for live experiences.

<div align="center">

### Results : Static Image
<img src="assets/Screenshot%202026-12-24%20104539.png" alt="Static Image Result" width="600"/>

<br/><br/>

### Results : Web Camera
<img src="assets/Screenshot%202026-12-24%20104624.png" alt="Web Camera Result" width="400"/>

</div>

Using MediaPipe we will estimate 468 face landmarks in live video, which could be really helpful in AR effects utilizing facial surface geometry and face recognition. In this project we've also used partial static image to discover as many landmarks as possible.

## Citation (MediaPipe)

```bibtex
@article{lugaresi2019mediapipe,
  title={Mediapipe: A framework for building perception pipelines},
  author={Lugaresi, Camillo and Tang, Jiuqiang and Nash, Hadon and McClanahan, Chris and Uboweja, Esha and Hays, Michael and Zhang, Fan and Chang, Chuo-Ling and Yong, Ming Guang and Lee, Juhyun and others},
  journal={arXiv preprint arXiv:1906.08172},
  year={2019}
}
