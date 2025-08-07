#include <yaml-cpp/yaml.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <iostream>
#include <numeric>
#include <vector>
#include <string>
#include <filesystem>
#include <algorithm>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <Eigen/Core>
#include <boost/functional/hash/hash.hpp>

#include <torch_cpp/torch_cpp.hpp>

const double MIN_DISTANCE = 1.0;
const double VOXEL_RESOLUTION = 0.0001;
const int BINS = 256;

class Vector3iHash {
   public:
    size_t operator()(const Eigen::Vector3i &x) const {
        size_t seed = 0;
        boost::hash_combine(seed, x[0]);
        boost::hash_combine(seed, x[1]);
        boost::hash_combine(seed, x[2]);
        return seed;
    }
};

namespace lidar2cam{
    namespace utils{
        bool parse_K(const YAML::Node& config, std::string name, cv::Mat& K);
        void parse_D(const YAML::Node& config, std::string name, cv::Mat& D);

        std::vector<cv::Scalar> gen_color_list(int color_cnt = 512);

        std::vector<std::string> get_file_list(std::string folderPath, std::string targetExtension);

        void log_cvmat(const cv::Mat& mat, const std::string& name = "Mat");

        //
        void _update_voxel_map(const pcl::PointCloud<pcl::PointXYZI>::Ptr &cloud, std::unordered_map<Eigen::Vector3i, Eigen::Vector4d, Vector3iHash>& voxel_grid_);
        void _voxel_map_to_mat(const std::unordered_map<Eigen::Vector3i, Eigen::Vector4d, Vector3iHash>& voxel_grid_, Eigen::MatrixXd &voxel_map);
        void _voxel_map_normalize_intensity(Eigen::MatrixXd &voxel_map);
        void _lidar_image(const Eigen::MatrixXd &voxel_map,const Eigen::Matrix3d& LIDAR_K, cv::Mat &intensity_image_, cv::Mat &index_image_);
        double _estimate_camera_fov(const cv::Size &image_size, const Eigen::Matrix3d &K);
        
    
        cv::Ptr<cv::Feature2D> create_super_point(std::string weight_path);
        cv::Ptr<_cv::SuperGlue> create_super_glue(std::string weight_path);
        
        int _find_near_index(const cv::Mat &index_image, int base_x, int base_y);
    }
}





