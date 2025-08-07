#include "cmdline.h"
#include <spdlog/spdlog.h>
#include "include/utils.h"

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>

#include <opencv2/opencv.hpp>

#include <iostream>
using namespace std;



int main(int argc, char *argv[])
{
  spdlog::info("Welcome to use lidar2cam calib tool!");

  cmdline::parser parser;
  parser.add<string>("pcd", 'p', "pcd dir", true, "");
  parser.add<int>("num", 'n', "pcd num", false, 10, cmdline::range(1, 100));
  parser.add<string>("img", 'i', "img dir", true, "");
  parser.add<string>("cfg", 'c', "cfg file", true, "");
  parser.add<string>("out", 'o', "out dir", true, "");
  parser.add<double>("scale", 's', "scale lidar img", false, 1.0);
  parser.add("verbose", '\0', "verbose when calib");

  parser.parse_check(argc, argv);

  //
  spdlog::info("loading config yaml...");
  std::string config_path = parser.get<string>("cfg");
  YAML::Node config = YAML::LoadFile(config_path);
  cv::Mat K, D;
  lidar2cam::utils::parse_K(config, "K", K);
  lidar2cam::utils::parse_D(config, "D", D);
  lidar2cam::utils::log_cvmat(K, "K");
  lidar2cam::utils::log_cvmat(D, "D");

  // 
  double scale = parser.get<double>("scale");
  int lidar_img_size = 1080*scale;
  cv::Size LIDAR_IMAGE_SIZE(lidar_img_size, lidar_img_size);
  double lidar_fov = 80;
  double LIDAR_FOV = lidar_fov * M_PI / 180;
  double fx = static_cast<double>(LIDAR_IMAGE_SIZE.width) / 2.0 / std::tan(LIDAR_FOV / 2.0);
  Eigen::Matrix3d LIDAR_K;
  LIDAR_K << fx, 0, static_cast<double>(LIDAR_IMAGE_SIZE.width) / 2.0, 0, fx, static_cast<double>(LIDAR_IMAGE_SIZE.height) / 2.0, 0, 0, 1;

  //
  spdlog::info("loading img files...");
  std::string img_dir = parser.get<string>("img");
  std::vector<std::string> img_files = lidar2cam::utils::get_file_list(img_dir, ".jpg");
  assert(img_files.size() > 0);
  spdlog::info("{}(1/{})", img_files[0], img_files.size());
  cv::Mat img = cv::imread(img_dir + "/" + img_files[0], cv::IMREAD_COLOR);
  cv::cvtColor(img, img, cv::COLOR_BGR2GRAY);
  cv::equalizeHist(img, img);
  double scale_img = (double)lidar_img_size / (double)img.rows;
  int resize_width = (int)(img.cols * scale_img);
  cv::resize(img, img, cv::Size(resize_width, lidar_img_size));

  //
  spdlog::info("loading pcd files and generate voxel map ...");
  std::unordered_map<Eigen::Vector3i, Eigen::Vector4d, Vector3iHash> voxel_grid_;
  int pcd_num = parser.get<int>("num");
  std::string pcd_dir = parser.get<string>("pcd");
  std::vector<std::string> pcd_files = lidar2cam::utils::get_file_list(pcd_dir, ".pcd");
  assert(pcd_files.size() > 0);
  int pcd_cnt = 0;
  for(const auto & pcd_path : pcd_files) {
    spdlog::info("{0}", pcd_path);

    //
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZI>());
    if (pcl::io::loadPCDFile<pcl::PointXYZI>(pcd_dir + "/" + pcd_path, *cloud) == -1) {  
        spdlog::error("Failed to load PCD file: {}", pcd_path);
        continue;  
    }

    // generate voxel map
    lidar2cam::utils::_update_voxel_map(cloud, voxel_grid_);

    //
    pcd_cnt++;
    if(pcd_cnt >= pcd_num)
      break;
  }
  assert(pcd_cnt > 0);

  // 
  spdlog::info("generate lidar img ...");
  Eigen::MatrixXd voxel_map;
  lidar2cam::utils::_voxel_map_to_mat(voxel_grid_, voxel_map);
  lidar2cam::utils::_voxel_map_normalize_intensity(voxel_map);
  cv::Mat intensity_image_ = cv::Mat(LIDAR_IMAGE_SIZE.height, LIDAR_IMAGE_SIZE.width, CV_8UC1, cv::Scalar(0));
  cv::Mat index_image_ = cv::Mat(LIDAR_IMAGE_SIZE.height, LIDAR_IMAGE_SIZE.width, CV_32SC1, cv::Scalar(-1));
  lidar2cam::utils::_lidar_image(voxel_map, LIDAR_K, intensity_image_, index_image_);

  //
  std::string output_folder = parser.get<std::string>("out");
  std::string superpoint_weight_path = config["superpoint_weight_path"].as<std::string>();
  std::string superglue_weight_path = config["superglue_weight_path"].as<std::string>();
  cv::Ptr<cv::Feature2D> super_point_ = lidar2cam::utils::create_super_point(superpoint_weight_path);
  cv::Ptr<_cv::SuperGlue> super_glue_ = lidar2cam::utils::create_super_glue(superglue_weight_path);
  std::vector<std::vector<cv::KeyPoint>> keyPointsList(2);
  std::vector<cv::Mat> descriptorsList(2);
  super_point_->detectAndCompute(img, cv::Mat(), keyPointsList[0], descriptorsList[0]);
  super_point_->detectAndCompute(intensity_image_, cv::Mat(), keyPointsList[1], descriptorsList[1]);
  std::vector<cv::DMatch> matches;
  super_glue_->match(descriptorsList[0], keyPointsList[0], img.size(), descriptorsList[1], keyPointsList[1], intensity_image_.size(), matches);
  std::string output_intensity_img_path = output_folder + "/lidar.png";
  cv::imwrite(output_intensity_img_path, intensity_image_);
  std::string output_camera_img_path = output_folder + "/camera.png";
  cv::imwrite(output_camera_img_path, img);
  std::vector<char> matchMask(matches.size(), 1);
  std::vector<cv::Point2f> pts1;
  std::vector<cv::Point2f> pts2;
  for (std::size_t i = 0; i < matches.size(); ++i) {
      pts2.emplace_back(keyPointsList[0][matches[i].queryIdx].pt);
      pts1.emplace_back(keyPointsList[1][matches[i].trainIdx].pt);
  }
  cv::Mat H = cv::findHomography(pts1, pts2, cv::RANSAC, 4, matchMask);
  cv::Mat match_res_img;
  cv::drawMatches(img, keyPointsList[0], intensity_image_, keyPointsList[1], matches, match_res_img, cv::Scalar::all(-1), cv::Scalar::all(-1), matchMask, cv::DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);
  int no_mask_num = 0;
  for (int i = 0; i < matchMask.size(); i++)
      if (matchMask[i] == 1) no_mask_num++;
  cv::putText(match_res_img, std::to_string(no_mask_num), cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 0, 255), 2);
  std::string output_match_img_path = output_folder + "/match.png";
  cv::imwrite(output_match_img_path, match_res_img);

  // calib
  std::vector<cv::Point3f> pts_3d_;
  std::vector<cv::Point2f> pts_2d_;
  for (int i = 0; i < matches.size(); i++) {
    const auto &match = matches[i];
    int queryIdx = match.queryIdx;
    int trainIdx = match.trainIdx;

    const cv::KeyPoint &kp_img = keyPointsList[0][queryIdx];
    const cv::KeyPoint &kp_pcd = keyPointsList[1][trainIdx];

    if (int(matchMask[i]) == 0) continue;

    int pt_idx = index_image_.at<int>(static_cast<int>(kp_pcd.pt.y), static_cast<int>(kp_pcd.pt.x));
    if (pt_idx < 0) pt_idx = lidar2cam::utils::_find_near_index(index_image_, kp_pcd.pt.x, kp_pcd.pt.y);
    if (pt_idx < 0) continue;

    pts_2d_.emplace_back(cv::Point2f(kp_img.pt.x/scale_img, kp_img.pt.y/scale_img));
    pts_3d_.emplace_back(cv::Point3f(voxel_map(pt_idx, 0), voxel_map(pt_idx, 1), voxel_map(pt_idx, 2)));
  }
  cv::Mat rvec, tvec;
  // bool sucess = cv::solvePnPRansac(pts_3d_, pts_2d_, K, cv::Mat(), rvec, tvec);
  bool sucess = cv::solvePnP(pts_3d_, pts_2d_, K, cv::Mat(), rvec, tvec);
  if(sucess) {
    cv::Mat R_cv;
    cv::Rodrigues(rvec, R_cv);
    lidar2cam::utils::log_cvmat(R_cv, "R(calib)");
    lidar2cam::utils::log_cvmat(tvec, "t(calib)");

    std::vector<cv::Scalar> color_list_ = lidar2cam::utils::gen_color_list();
    std::vector<int> color_idx;
    cv::Mat objs(voxel_map.rows(), 1, CV_32FC3);
    for (int i = 0; i < voxel_map.rows(); i++) {
        const auto &p = voxel_map.row(i);
        objs.at<cv::Vec3f>(i) = cv::Vec3f(p(0), p(1), p(2));
        double idx = p(3);
        if (idx < 0) idx = 0;
        if (idx > 255) idx = 255;
        idx = idx / 255.0 * (color_list_.size() - 1);
        color_idx.push_back(int(idx));
    }
    cv::Vec3d r1 = rvec;
    cv::Vec3d t1 = tvec;
    cv::Mat imgpoints;
    cv::projectPoints(objs, r1, t1, K, cv::Mat(), imgpoints);
    cv::cvtColor(img, img, cv::COLOR_GRAY2BGR);
    for (int i = 0; i < imgpoints.rows; i++) {
        cv::circle(img, cv::Point2f(imgpoints.at<cv::Vec2f>(i)[0], imgpoints.at<cv::Vec2f>(i)[1]), 2, color_list_[color_idx[i]], -1);
    }
    std::string output_calib_img_path = output_folder + "/calibres.png";
    cv::imwrite(output_calib_img_path, img);
  }
  else
    spdlog::info("Calib failed!");

  return 0;
}