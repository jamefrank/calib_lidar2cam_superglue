#include "utils.h"
#include "spdlog/spdlog.h"

bool lidar2cam::utils::parse_K(const YAML::Node & config, std::string name, cv::Mat & K)
{
    if(config[name]){
        if(config[name].IsSequence()){
            int num = config[name].size();
            if(9==num || 3==num){
                std::vector<float> tmp;   
                if(9 == num){
                    for(int i=0; i<num; i++){
                        float value = config[name][i].as<float>();
                        tmp.push_back(value);
                    }
                }
                if(3 == num){
                    for(int i=0; i<num; i++){
                        for (int j = 0; j < config[name][i].size(); ++j) {
                            float value = config[name][i][j].as<float>();
                            tmp.push_back(value);
                        }
                    }
                }
                K = cv::Mat(3, 3, CV_32F, tmp.data()).clone();
                return true;
            }
            else
                spdlog::error("3x3 or 9 supported");
        }
        else
            spdlog::error("[{0}] not list", name);
    }
    else{
        spdlog::error("{0} not exists", name);
    }
    
    return false;
}

void lidar2cam::utils::parse_D(const YAML::Node & config, std::string name, cv::Mat & D_)
{
    std::vector<float> D;   //TODO
    for (std::size_t i = 0; i < config["D"].size(); ++i) {
        float value = config["D"][i].as<float>();
        D.push_back(value);
    }
    D_ = cv::Mat(1, D.size(), CV_32F, D.data()).clone();
}

std::vector<cv::Scalar> lidar2cam::utils::gen_color_list(int color_cnt)
{
    std::vector<cv::Scalar> color_list_;

    // Create a 1D array with values from 0 to color_cnt - 1
    cv::Mat gray = cv::Mat::zeros(color_cnt, 1, CV_8UC1);
    for (int i = 0; i < color_cnt; ++i) gray.at<uchar>(i) = static_cast<uchar>(i);

    // Apply the colormap to the grayscale image
    cv::Mat color_map;
    cv::applyColorMap(gray, color_map, cv::COLORMAP_JET);

    for (int i = 0; i < color_map.rows; ++i) {
        for (int j = 0; j < color_map.cols; ++j) {
            cv::Vec3b bgr_value = color_map.at<cv::Vec3b>(i, j);
            auto rgb_value = cv::Scalar(bgr_value[0], bgr_value[1], bgr_value[2]);
            color_list_.push_back(rgb_value);
        }
    }

    return color_list_;
}

std::vector<std::string> lidar2cam::utils::get_file_list(std::string folderPath, std::string targetExtension)
{
    std::vector<std::string> fileList;
    if (std::filesystem::exists(folderPath) && std::filesystem::is_directory(folderPath)) {
        for (const auto& entry : std::filesystem::directory_iterator(folderPath)) {
            if (entry.is_regular_file()) {
                std::string fileExtension = entry.path().extension().string();
                if (fileExtension == targetExtension) {
                    fileList.push_back(entry.path().filename().string());
                }
            }
        }

        std::sort(fileList.begin(), fileList.end());
    }
    return fileList;
}

void lidar2cam::utils::log_cvmat(const cv::Mat & mat, const std::string & name)
{
    std::ostringstream oss;
    oss << name << " = " << std::endl << mat << std::endl;
    spdlog::info("{}", oss.str());
}

void lidar2cam::utils::_update_voxel_map(const pcl::PointCloud<pcl::PointXYZI>::Ptr & cloud, std::unordered_map<Eigen::Vector3i,Eigen::Vector4d,Vector3iHash>& voxel_grid_)
{
    for (const auto &point : cloud->points) {
        Eigen::Vector4d pt;
        pt << point.x, point.y, point.z, point.intensity;

        //
        if (pt.head<3>().norm() < MIN_DISTANCE) {
            continue;
        }

        //
        const Eigen::Vector3i coord = (pt / VOXEL_RESOLUTION).array().floor().cast<int>().head<3>();
        voxel_grid_[coord] = pt;
    }
}

void lidar2cam::utils::_voxel_map_to_mat(const std::unordered_map<Eigen::Vector3i,Eigen::Vector4d,Vector3iHash>& voxel_grid_, Eigen::MatrixXd & voxel_map)
{
    voxel_map.resize(voxel_grid_.size(), 4);
    int cnt = 0;
    for (const auto &voxel : voxel_grid_) {
        voxel_map.row(cnt++) << voxel.second.transpose();
    }
}

void lidar2cam::utils::_voxel_map_normalize_intensity(Eigen::MatrixXd & voxel_map)
{
    const int num_voxels = voxel_map.rows();
    if (num_voxels <= 0) return;

    std::vector<int> sorted_indices(num_voxels);
    std::iota(sorted_indices.begin(), sorted_indices.end(), 0);  // 生成连续整数序列
    std::sort(sorted_indices.begin(), sorted_indices.end(), [&voxel_map](int i1, int i2) { return voxel_map(i1, 3) < voxel_map(i2, 3); });  // 按第四列排序

    for (int i = 0; i < num_voxels; i++) voxel_map(sorted_indices[i], 3) = static_cast<double>(i * BINS) / static_cast<double>(num_voxels - 1);
}

void lidar2cam::utils::_lidar_image(const Eigen::MatrixXd & voxel_map, const Eigen::Matrix3d& LIDAR_K, cv::Mat &intensity_image_, cv::Mat &index_image_)
{
    //
    intensity_image_.setTo(cv::Scalar(0));
    index_image_.setTo(cv::Scalar(-1));
    cv::Size LIDAR_IMAGE_SIZE  = index_image_.size();

    //
    Eigen::Matrix3d R_camera_lidar;
    R_camera_lidar << 0, -1, 0, 0, 0, -1, 1, 0, 0;
    Eigen::Vector3d t_camera_lidar;
    t_camera_lidar << 0, 0, 0;

    //
    // double lidar_fov = _estimate_lidar_fov(voxel_map);
    // lidar_fov = lidar_fov * 1.0;
    // std::cout << "lidar fov: " << lidar_fov * 180.0 / M_PI << "[deg]" << std::endl;
    // double fx = static_cast<double>(LIDAR_IMAGE_SIZE.width) / 2.0 / std::tan(lidar_fov / 2.0);
    // Eigen::Matrix3d lidar_k;
    // lidar_k << fx, 0, static_cast<double>(LIDAR_IMAGE_SIZE.width) / 2.0, 0, fx, static_cast<double>(LIDAR_IMAGE_SIZE.height) / 2.0, 0, 0, 1;

    //
    int num_voxels = voxel_map.rows();
    Eigen::MatrixX3d pts_camera = (voxel_map.block(0, 0, voxel_map.rows(), 3) * R_camera_lidar.transpose()).rowwise() + t_camera_lidar.transpose();
    Eigen::MatrixX3d normalized_pts_camera = pts_camera.rowwise().normalized();
    Eigen::VectorXd inv_z = 1.0 / pts_camera.col(2).array();
    Eigen::MatrixX3d pts_normal = pts_camera.array().colwise() * inv_z.array();
    Eigen::MatrixX3d pts_img = pts_normal * LIDAR_K.transpose();

    //
    double camera_fov = _estimate_camera_fov(LIDAR_IMAGE_SIZE, LIDAR_K);
    double min_z = 1.0 * std::cos(camera_fov);
    for (int i = 0; i < num_voxels; i++) {
        if (pts_img(i, 0) < 0 || pts_img(i, 0) >= LIDAR_IMAGE_SIZE.width || pts_img(i, 1) < 0 || pts_img(i, 1) >= LIDAR_IMAGE_SIZE.height) {
            continue;
        }
        if (normalized_pts_camera(i, 2) < min_z) continue;

        //
        intensity_image_.at<uchar>(static_cast<int>(pts_img(i, 1)), static_cast<int>(pts_img(i, 0))) = static_cast<uchar>(voxel_map(i, 3));
        index_image_.at<int>(static_cast<int>(pts_img(i, 1)), static_cast<int>(pts_img(i, 0))) = i;
    }
}

double lidar2cam::utils::_estimate_camera_fov(const cv::Size & image_size, const Eigen::Matrix3d & K)
{
// 定义图像中的三个点
    Eigen::MatrixXd imgPts(3, 2);
    imgPts << 0.0, 0.0, static_cast<double>(image_size.width) / 2.0, 0.0, 0.0, static_cast<double>(image_size.height) / 2.0;

    // 归一化图像点
    Eigen::MatrixXd normalizedPts(3, 3);
    normalizedPts.col(0) = (imgPts.col(0).array() - K(0, 2)) / K(0, 0);
    normalizedPts.col(1) = (imgPts.col(1).array() - K(1, 2)) / K(1, 1);
    normalizedPts.col(2).setOnes();

    // 计算归一化点的范数
    Eigen::VectorXd norms = normalizedPts.rowwise().norm();
    normalizedPts = normalizedPts.array().colwise() / norms.array();

    // 计算视场角
    Eigen::VectorXd fovs = Eigen::acos(normalizedPts.col(2).array());
    double fov = fovs.maxCoeff();

    return fov;
}

cv::Ptr<cv::Feature2D> lidar2cam::utils::create_super_point(std::string weight_path)
{
    _cv::SuperPoint::Param superPointParam;
    superPointParam.pathToWeights = weight_path;
    superPointParam.distThresh = 2;
    superPointParam.borderRemove = 4;
    superPointParam.confidenceThresh = 0.005;
    superPointParam.gpuIdx = 0;
    cv::Ptr<cv::Feature2D> super_point_ = _cv::SuperPoint::create(superPointParam);
    spdlog::info("SuperPoint weights loaded");
    
    return super_point_;
}

cv::Ptr<_cv::SuperGlue> lidar2cam::utils::create_super_glue(std::string weight_path)
{
    double match_score = 0.2;
    _cv::SuperGlue::Param superGlueParam;
    superGlueParam.pathToWeights = weight_path;
    superGlueParam.matchThreshold = match_score;
    superGlueParam.gpuIdx = 0;
    cv::Ptr<_cv::SuperGlue> super_glue_ = _cv::SuperGlue::create(superGlueParam);
    spdlog::info("SuperGlue weights loaded");

    return super_glue_;
}

int lidar2cam::utils::_find_near_index(const cv::Mat & index_image, int base_x, int base_y)
{
    for (int ir = -1; ir <= 1; ir++) {
        for (int ic = -1; ic <= 1; ic++) {
            int x = base_x + ic;
            int y = base_y + ir;
            if (x < 0 || x >= index_image.cols || y < 0 || y >= index_image.rows) continue;
            int idx = index_image.at<int>(y, x);
            if (idx >= 0) return idx;
        }
    }
    return -1;
}


