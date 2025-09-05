#[macro_use]
extern crate peroxide;
use clap::Parser;
use itertools::izip;
use peroxide::fuga::*;
use plotly::{
    common::{color::NamedColor, *},
    layout::*,
    BoxPlot, Histogram, Plot, Scatter,
};
use polars::prelude::{DataFrame, Series, *};
use rayon::prelude::*;
use regex::Regex;
use serde::Deserialize;
use std::panic;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::{
    collections::HashMap,
    fs::{self, File},
};

//A program for fitting 4 parameter logorithmic curves to CETSA Mass Spec data
#[derive(Parser, Debug)]
#[command(version, about)]
struct Args {
    //Path to file containing raw data
    #[arg(short, long, required = true)]
    data_file: PathBuf,

    //Path to configuration toml file
    #[arg(short, long, required = true)]
    config_file: PathBuf,
}

#[derive(Deserialize)]
struct Treatments {
    all: Vec<String>,
    control: String,
    test: Vec<String>,
}

#[derive(Deserialize)]
struct Config {
    temperatures: Vec<String>,
    treatments: Treatments,
    data_columns: HashMap<String, Vec<String>>,
}

//equation for fitting the curve
fn pl4(x: &Vec<f64>, n: Vec<AD>) -> Option<Vec<AD>> {
    Some(
        x.clone()
            .into_iter()
            .map(|t| AD1(t, 1f64))
            .map(|t| {
                let b = -1f64 * AD1(10f64, 1f64).pow(n[0]);
                let c = 37f64 + n[1] * 25f64; //scale 0 to 37 and 1 to 62
                let d = n[2];
                d + ((1f64 - d) / (1f64 + (c / t).pow(b)))
            })
            .collect(),
    )
}
//equation for getting data from given x
fn optimal_data_calc(x: f64, n: &Vec<f64>) -> f64 {
    n[2] + ((1f64 - n[2]) / (1f64 + (n[1] / x).pow(n[0])))
}

fn multimelt(
    frame: &mut DataFrame,
    id_var: &[&str],
    value_vars: &Vec<String>,
) -> Result<DataFrame, Box<dyn Error>> {
    let mut m_frame = DataFrame::default();
    let mut first = 0;
    for column in value_vars.iter() {
        if first == 0 {
            m_frame = frame.melt(id_var, &[column]).unwrap();
            first += 1;
        } else {
            let temp = frame.melt(id_var, &[column]).unwrap();
            m_frame.vstack_mut(&temp).unwrap();
        }
    }
    return Ok(m_frame);
}

fn group_bargraph(
    frame: &DataFrame,
    column: &str,
    path: &str,
    control_treatment: &str,
    test_treatment: &str,
) -> Result<(), Box<dyn Error>> {
    let x = Arc::new(Mutex::new(Vec::new()));
    let y_control = Arc::new(Mutex::new(Vec::new()));
    let y_test = Arc::new(Mutex::new(Vec::new()));
    let group_vec = Arc::new(Mutex::new(Vec::new()));
    let _ = frame
        .group_by(["group"])
        .unwrap()
        .apply(|group| {
            let mut x = x.lock().unwrap();
            let mut y_control = y_control.lock().unwrap();
            let mut y_test = y_test.lock().unwrap();
            let mut group_vec = group_vec.lock().unwrap();

            (*y_control).push(group[column].f64().unwrap().into_no_null_iter().collect());
            (*y_test).push(
                group[format!("{column}_{test_treatment}").as_str()]
                    .f64()
                    .unwrap()
                    .into_no_null_iter()
                    .collect(),
            );

            let group_name: String;
            if let Ok(AnyValue::String(valid)) = group["group"].get(0) {
                group_name = valid.to_string();
            } else {
                panic!("group name was not valid utf8");
            }

            (*group_vec).push(group_name);
            (*x).push(
                group["temp"]
                    .f64()
                    .unwrap()
                    .into_no_null_iter()
                    .collect::<Vec<f64>>(),
            );

            Ok(group)
        })
        .unwrap();

    let mut plot = Plot::new();
    let x = Arc::try_unwrap(x).unwrap().into_inner().unwrap();
    let y_control = Arc::try_unwrap(y_control).unwrap().into_inner().unwrap();
    let y_test = Arc::try_unwrap(y_test).unwrap().into_inner().unwrap();
    let group_vec = Arc::try_unwrap(group_vec).unwrap().into_inner().unwrap();

    for (data, treatment) in (vec![
        y_control.into_iter().zip(x.clone()).zip(&group_vec),
        y_test.into_iter().zip(x).zip(&group_vec),
    ])
    .into_iter()
    .zip(vec![control_treatment, test_treatment])
    {
        for ((y_data, x_data), replicate) in data {
            let trace = BoxPlot::new_xy(x_data, y_data)
                .name(&(treatment.to_owned() + " " + replicate.as_str()));
            plot.add_trace(trace);
        }
    }
    let layout = Layout::new()
        .box_mode(BoxMode::Group)
        .x_axis(Axis::new().title(Title::new("Temperature (deg C)")))
        .y_axis(Axis::new().title(Title::new("Normalized Abundance")));
    plot.set_layout(layout);
    plot.write_html(PathBuf::from(path));

    Ok(())
}

fn histogram_plot(
    frame: &DataFrame,
    column: &str,
    x_title: &str,
    path: &str,
) -> Result<(), Box<dyn Error>> {
    let data = frame[column]
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect::<Vec<f64>>();
    let trace = Histogram::new(data);
    let layout = Layout::new()
        .x_axis(Axis::new().title(Title::new(x_title)))
        .y_axis(Axis::new().title(Title::new("Count")));
    let mut plot = Plot::new();
    plot.set_layout(layout);
    plot.add_trace(trace);
    plot.write_html(PathBuf::from(path));

    Ok(())
}

fn delta(
    frame: &DataFrame,
    data_column: &str,
    re: &Regex,
    treatments: &Vec<String>,
) -> Result<DataFrame, Box<dyn Error>> {
    //calculate the delta IC50s
    let mut frame =
        treatments
            .iter()
            .fold(frame.clone(), |folding_frame, treatment| -> DataFrame {
                let delta_treat_name: String = format!("delta_{}_{}", data_column, treatment);
                let delta_mean_name: String = format!("delta_{}_mean_{}", data_column, treatment);
                let delta_std_name: String = format!("delta_{}_std_{}", data_column, treatment);

                let mut folding_frame = folding_frame
                    .group_by(["group"])
                    .unwrap()
                    .par_apply(|mut group| {
                        let mut delta_treatment = &group
                            [format!("{data_column}_{treatment}").as_str()]
                            - &group[data_column];
                        delta_treatment.rename(&delta_treat_name);
                        group.with_column(delta_treatment)?;
                        Ok(group)
                    })
                    .unwrap();

                folding_frame = folding_frame
                    .group_by(["Description"])
                    .unwrap()
                    .par_apply(|mut protein| {
                        let mut delta_mean = protein[delta_treat_name.as_str()].mean_as_series();
                        delta_mean = delta_mean.new_from_index(0, protein["Description"].len());
                        delta_mean.rename(&delta_mean_name);
                        protein.with_column(delta_mean)?;

                        let mut delta_std =
                            protein[delta_treat_name.as_str()].std_as_series(0).unwrap();
                        delta_std =
                            delta_std.new_from_index(0, protein[delta_treat_name.as_str()].len());
                        delta_std.rename(&delta_std_name);
                        protein.with_column(delta_std)?;
                        Ok(protein)
                    })
                    .unwrap();
                folding_frame
            });

    //calculate the mean delta and std dev across replicates
    //for each protein

    //drop any data that resulted in a nan
    let std_or_mean = Regex::new(r"mean|std").unwrap();
    let mut no_nan = frame
        .select(
            frame
                .get_column_names()
                .iter()
                .filter(|name| std_or_mean.is_match(name)),
        )
        .unwrap();
    let no_nan_init = no_nan.pop().unwrap().is_not_nan().unwrap();
    let no_nan = no_nan.iter().fold(no_nan_init, |keepers, column| {
        keepers & column.is_not_nan().unwrap()
    });
    frame = frame.filter(&no_nan)?;
    frame.sort_in_place(
        [format!("delta_{}_{}", data_column, treatments[0]).as_str()],
        true,
        false,
    )?;
    println!("Sorted delta frame");

    let gene_name = &frame["Description"].str()?;
    let mut gene_name = gene_name
        .into_iter()
        .map(|desc| -> String { re.replace(desc.unwrap(), "$gene").to_string() })
        .collect::<StringChunked>();
    gene_name.rename("gene");
    frame.with_column(gene_name)?;

    //drop data with very large differences in the delta IC50 between replicates
    treatments.iter().for_each(|treatment| {
        let delta_mean_name = format!("delta_{}_mean_{}", data_column, treatment);
        let delta_std_name = format!("delta_{}_std_{}", data_column, treatment);
        println!(
            "Std dev of delta {} for {}: {}\n\nfiltering...",
            data_column,
            treatment,
            frame[delta_mean_name.as_str()].std_as_series(0).unwrap()
        );

        let delta_std_cutoff = frame[delta_std_name.as_str()]
            .f64()
            .unwrap()
            .std(1)
            .unwrap()
            * 2.;

        let mask = abs(&frame[delta_std_name.as_str()])
            .unwrap()
            .lt(delta_std_cutoff)
            .unwrap();
        frame = frame.filter(&mask).unwrap();
        println!(
            "New std dev of delta {} for {}: {}",
            data_column,
            treatment,
            frame[delta_mean_name.as_str()].std_as_series(0).unwrap()
        );
    });

    Ok(frame)
}

fn filter_by_desc(df: &DataFrame, mask: &ChunkedArray<BooleanType>) -> PolarsResult<DataFrame> {
    let uniq_desc = df.column("Description")?.filter(&!mask)?.unique()?;
    return df.filter(&!is_in(df.column("Description")?, &uniq_desc)?);
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Args = Args::parse();
    let config: Config = toml::from_str(&std::fs::read_to_string(args.config_file)?)?;

    println!(
        "Starting program with {} threads",
        rayon::current_num_threads()
    );
    println!("Creating graph directories");
    let folders = [
        "./graphs/IC50/fitted/up",
        "./graphs/IC50/fitted/down",
        "./graphs/IC50/fitted/random_sample",
        "./graphs/filters",
        "./graphs/medians",
        "./graphs/IC50/norm",
        "./graphs/D/fitted/up",
        "./graphs/D/fitted/down",
        "./graphs/D/fitted/random_sample",
        "./graphs/D/norm",
        "./csvs",
    ];
    for folder in folders {
        fs::create_dir_all(folder)?;
    }
    println!("Starting CsvReader");
    let data = CsvReader::from_path(args.data_file)?
        .has_header(true)
        .infer_schema(Some(5))
        .finish()?;
    println!("CSV loaded");

    let mut frames: HashMap<String, DataFrame> = config
        .treatments
        .all
        .iter()
        .map(|treatment| -> (String, DataFrame) {
            (
                treatment.clone(),
                data.select(&config.data_columns[treatment]).unwrap(),
            )
        })
        .collect();

    let mut new_column_names = vec!["Description"];
    new_column_names.extend(config.temperatures.iter().map(|val| val.as_str()));
    new_column_names.push("group");

    //compute median abundancy values
    let mut meds: HashMap<String, DataFrame> = frames
        .par_iter_mut()
        .map(|(treatment, frame): (&String, &mut DataFrame)| {
            frame.set_column_names(&new_column_names).unwrap();

            let mut m_frame =
                multimelt(frame, &["Description", "group"], &config.temperatures).unwrap();
            m_frame = m_frame.drop_nulls::<String>(None).unwrap();
            m_frame
                .set_column_names(&["Description", "group", "temp", "fc"])
                .unwrap();
            let medians = m_frame
                .group_by(["group"])
                .unwrap()
                .apply(|group| {
                    let mut group_med = group
                        .group_by(["group", "temp"])
                        .unwrap()
                        .select(["fc"])
                        .median()
                        .unwrap();

                    let float_temps = group_med
                        .column("temp")
                        .unwrap()
                        .str()
                        .unwrap()
                        .into_iter()
                        .map(|temp| {
                            temp.unwrap()
                                .parse::<f64>()
                                .expect("temp could not be converted to float")
                        })
                        .collect::<Series>();

                    group_med.replace("temp", float_temps).unwrap();
                    group_med.sort_in_place(["temp"], false, false).unwrap();

                    let fc = group_med["fc_median"].f64().unwrap();
                    let norm_fc;
                    if let Ok(AnyValue::Float64(fc_37)) = fc.get_any_value(0) {
                        norm_fc = fc / fc_37;
                    } else {
                        panic!("first fold change was not an f64");
                    }
                    group_med.replace("fc_median", norm_fc).unwrap();

                    Ok(group_med)
                })
                .unwrap();
            println!("Medians: {}", medians);

            return (treatment.clone(), medians);
        })
        .collect();

    // most likely source of matrix unwrap on None errors is bad initial params
    // a certain number are to be expected just because of how messy the data is
    // unwraps from LM fitting are handled instead by gradient descent
    let n_init: Vec<f64> = vec![1f64, 1f64, 0.2f64];
    let best = Arc::new(Mutex::new(1f64));
    let opt_param = Arc::new(Mutex::new(n_init.clone()));
    //fit curves to each dataset/replicate save parameters of best fit
    meds.par_iter().for_each(|(_treatment, frame)| {
        let _ = frame
            .group_by(["group"])
            .unwrap()
            .par_apply(|group| {
                let x: Vec<f64> = group["temp"].f64()?.into_no_null_iter().collect();
                let y: Vec<f64> = group["fc_median"].f64()?.into_no_null_iter().collect();
                let data = peroxide::hstack!(x, y);

                let mut opt = Optimizer::new(data, pl4);
                let popt = opt
                    .set_init_param(n_init.clone())
                    .set_max_iter(100)
                    .set_method(LevenbergMarquardt)
                    .set_lambda_init(0.5f64)
                    .optimize();

                let mut best = best.lock().unwrap();
                if *best > opt.get_error() {
                    *best = opt.get_error();
                    *opt_param.lock().unwrap() = popt;
                }

                Ok(group)
            })
            .unwrap();
    });

    let opt_param: Vec<f64> = Arc::try_unwrap(opt_param).unwrap().into_inner().unwrap();

    //calculate correction factors for each dataset/replicate
    meds.par_iter_mut().for_each(|(_treatment, frame)| {
        *frame = frame
            .group_by(["group"])
            .unwrap()
            .par_apply(|mut group| {
                let optimal_fc = group["temp"]
                    .f64()
                    .unwrap()
                    .apply_values(|value| {
                        let b = -1f64 * 10f64.pow(opt_param[0]);
                        let c = 37f64 + opt_param[1] * 25f64; //scale 0 to 37 and 1 to 62
                        let d = opt_param[2];
                        let unscaled = vec![b, c, d];

                        optimal_data_calc(value, &unscaled)
                    })
                    .into_series();

                let mut correction_factor = &optimal_fc / &group["fc_median"];
                correction_factor.rename("correction");
                group.with_column(correction_factor).unwrap();

                Ok(group)
            })
            .unwrap();
    });

    println!("{}", best.lock().unwrap());
    println!("{:?}", opt_param);

    //plot overall abundancies at each temp
    frames.par_iter().for_each(|(treatment, frame)| {
        let mut plot = Plot::new();

        frame
            .columns(&config.temperatures)
            .unwrap()
            .into_iter()
            .for_each(|column| {
                let y = column.f64().unwrap().into_no_null_iter().collect();

                let trace = BoxPlot::<f64, f64>::new(y).name(column.name());

                plot.add_trace(trace);
            });

        let layout = Layout::new()
            .x_axis(
                Axis::new().title(Title::new("Temperature (deg C)")).range(
                    config
                        .temperatures
                        .iter()
                        .map(|temp| {
                            temp.parse::<i64>()
                                .expect("Error parsing temperatures to integer")
                        })
                        .collect::<Vec<i64>>(),
                ),
            )
            .y_axis(Axis::new().title(Title::new("Raw Abundance")));
        plot.set_layout(layout);

        let path = format!("./graphs/medians/{}.html", treatment);
        plot.write_html(PathBuf::from(path));
    });

    //use correction factors to normalize data
    let mut corr_frames: HashMap<String, DataFrame> = frames
        .iter()
        .map(|(treatment, frame)| -> (String, DataFrame) {
            println!("Starting on corr_frames");
            let mut temp_frame;
            {
                temp_frame = frame.drop_nulls::<String>(None).unwrap();

                let mut norm_data = Vec::new();
                let mut num_data = temp_frame
                    .columns(&config.temperatures)
                    .unwrap()
                    .into_iter();
                let first_temp = num_data.next().unwrap();

                norm_data.push(first_temp / first_temp);
                for temper in num_data {
                    let norm_temper = temper / first_temp;
                    norm_data.push(norm_temper);
                }

                (1..(norm_data.len() + 1))
                    .zip(norm_data)
                    .for_each(|(i, temper)| {
                        temp_frame.replace_column(i, temper).unwrap();
                    });
                temp_frame.set_column_names(&new_column_names).unwrap();
                println!("Normalized frame {}", temp_frame);

                temp_frame = multimelt(
                    &mut temp_frame,
                    &["Description", "group"],
                    &config.temperatures,
                )
                .unwrap();
                temp_frame
                    .set_column_names(&["Description", "group", "temp", "fc"])
                    .unwrap();

                let float_temps = temp_frame
                    .column("temp")
                    .unwrap()
                    .str()
                    .unwrap()
                    .into_iter()
                    .map(|temp| {
                        temp.unwrap()
                            .parse::<f64>()
                            .expect("temp could not be converted to float")
                    })
                    .collect::<Series>();

                temp_frame.replace("temp", float_temps).unwrap();
                temp_frame.sort_in_place(["temp"], false, false).unwrap();
            }

            let mut corr_frame;
            {
                corr_frame = temp_frame
                    .join(
                        &meds[treatment],
                        ["group", "temp"],
                        ["group", "temp"],
                        JoinType::Inner.into(),
                    )
                    .expect("failed to join normalized whole data to median data");

                let mut corrected_fc = &corr_frame["fc"] * &corr_frame["correction"];
                corrected_fc.rename("corr_fc");
                corr_frame.with_column(corrected_fc).unwrap();

                //filter out data where the protein immediately melts or fails to melt at all
                let mask = [1, 2]
                    .iter()
                    .map(|idx| {
                        !(corr_frame["corr_fc"].gt_eq(1.1).unwrap()
                            & corr_frame["temp"]
                                .equal(
                                    config.temperatures[config.temperatures.len() - idx]
                                        .parse::<f64>()
                                        .unwrap(),
                                )
                                .unwrap())
                    })
                    .reduce(|total_mask, mask| total_mask & mask)
                    .expect("Error filtering corr_frame")
                    & !(corr_frame["corr_fc"].lt(0.25).unwrap()
                        & corr_frame["temp"]
                            .equal(config.temperatures[1].parse::<f64>().unwrap())
                            .unwrap());

                corr_frame = filter_by_desc(&corr_frame, &mask).unwrap();
            }
            let file = File::create(format!("./csvs/{treatment}_corrected_frame.csv"))
                .expect("failed to create csv");

            let _result = CsvWriter::new(file)
                .include_header(true)
                .with_separator(b',')
                .finish(&mut corr_frame)
                .unwrap();
            (treatment.clone(), corr_frame)
        })
        .collect::<HashMap<String, DataFrame>>();

    //fit curves to all the data
    let fitted_frames: HashMap<String, DataFrame> = corr_frames
        .par_iter()
        .map(|(treatment, frame)| -> (String, DataFrame) {
            println!("Starting {} fitted_frames", treatment);

            let mut fitting_frame = frame
                .group_by(["Description"])
                .unwrap()
                .apply(|protein| {
                    let mut grouped = protein
                        .group_by(["group"])
                        .unwrap()
                        .par_apply(|replicate| {
                            let x: Vec<f64> =
                                replicate["temp"].f64()?.into_no_null_iter().collect();
                            let y: Vec<f64> =
                                replicate["corr_fc"].f64()?.into_no_null_iter().collect();

                            let data = peroxide::hstack!(x, y);

                            let description;
                            if let AnyValue::String(valid) =
                                replicate["Description"].str().unwrap().get_any_value(0)?
                            {
                                description = valid;
                            } else {
                                panic!("Description did not contain valid Utf8");
                            }

                            let group;
                            if let AnyValue::String(valid) =
                                replicate["group"].str().unwrap().get_any_value(0)?
                            {
                                group = valid;
                            } else {
                                panic!("group did not contain valid Utf8");
                            }

                            let descent = |data, func| -> (Vec<f64>, f64) {
                                println! {"Trying grad descent"};
                                let mut opt = Optimizer::new(data, func);
                                opt.set_init_param(opt_param.clone());

                                let params = opt
                                    .set_max_iter(100_000)
                                    .set_method(GradientDescent)
                                    .set_lr(1f64)
                                    .optimize();
                                let rmse = opt.get_error();

                                (params, rmse)
                            };

                            //first attempt to fit curve with LM if that fails try gradient descent
                            let (popt, mut rmse) = match panic::catch_unwind(|| {
                                let mut opt = Optimizer::new(data.clone(), &pl4);
                                opt.set_init_param(opt_param.clone());

                                let params = opt
                                    .set_max_iter(100)
                                    .set_method(LevenbergMarquardt)
                                    .set_lambda_init(2f64)
                                    .optimize();
                                let rmse = opt.get_error();

                                (params, rmse)
                            }) {
                                Ok(params_rmse) => params_rmse, //on success return LM parameters and RMSE
                                Err(_) => descent(data, &pl4), //on failure use gradient descent method
                            };

                            if rmse.is_nan() {
                                println!("Replacing rmse NaN for {} in {}", description, treatment);
                                rmse = 1f64;
                            }

                            let c = 37f64 + popt[1] * 25f64;
                            let fitting_replicate = df!(
                                "Description" => &[description],
                                "rmse" => &[rmse],
                                "A" => &[1f64],
                                "B" => &[-1f64 * 10f64.pow(popt[0])],
                                "C" => &[c],
                                "D" => &[popt[2]],
                                "IC50" => &[c],
                                "group" => &[group]
                            )
                            .unwrap();

                            Ok(fitting_replicate)
                        })
                        .unwrap();

                    let mean_ic50 = grouped["IC50"].mean_as_series();
                    let mut mean_series = mean_ic50.new_from_index(0, grouped["IC50"].len());
                    mean_series.rename("IC50_mean");
                    grouped.with_column(mean_series).unwrap();

                    let ic50_std = grouped["IC50"].std_as_series(0)?;
                    let mut std_series = ic50_std.new_from_index(0, grouped["IC50"].len());
                    std_series.rename("IC50_std");
                    grouped.with_column(std_series).unwrap();

                    //drop the data if you dont get a curve for all 3 replicates
                    if grouped["Description"].len() != 3 {
                        grouped = df!(
                            "Description" => &[""; 0],
                            "rmse" => &[0.0; 0],
                            "A" => &[0.0; 0],
                            "B" => &[0.0; 0],
                            "C" => &[0.0; 0],
                            "D" => &[0.0; 0],
                            "IC50" => &[0.0; 0],
                            "group" => &[""; 0],
                            "IC50_mean" => &[0.0; 0],
                            "IC50_std" => &[0.0; 0]
                        )
                        .unwrap();
                    }

                    Ok(grouped)
                })
                .unwrap();

            println!(
                "\n\nMedian root mean squared error for {}: {}\n\n",
                treatment,
                fitting_frame["rmse"].median().unwrap()
            );
            fitting_frame.sort_in_place(["rmse"], false, false).unwrap();
            println!(
                "Std dev of IC50 std dev for {}: {:?}\n\nfiltering...",
                treatment,
                fitting_frame["IC50_std"].std_as_series(0).unwrap()
            );

            let path = format!("./graphs/filters/{}_rmse_pre_filter.html", treatment);
            histogram_plot(&fitting_frame, "rmse", "RMSE of fit", &path).unwrap();
            let path = format!(
                "./graphs/filters/{}_std_IC50_per_protein_pre_filter.html",
                treatment
            );
            histogram_plot(
                &fitting_frame,
                "IC50_std",
                "Std Dev of IC50 for each Protein",
                &path,
            )
            .unwrap();

            (treatment.clone(), fitting_frame)
        })
        .collect::<HashMap<String, DataFrame>>();

    let re = Regex::new(r"(.+)GN=(?P<gene>.+?) (.+)").expect("error generating regex");

    let joined = config.treatments.test.iter().fold(
        fitted_frames[&config.treatments.control].clone(),
        |total_frame: DataFrame, test_treatment: &String| -> DataFrame {
            total_frame
                .join(
                    &fitted_frames[test_treatment],
                    ["Description", "group"],
                    ["Description", "group"],
                    JoinArgs {
                        how: JoinType::Inner,
                        suffix: Some(format!("_{}", test_treatment)),
                        ..Default::default()
                    },
                )
                .expect("error joining fitted frames")
        },
    );

    let delta_d = delta(&joined, "D", &re, &config.treatments.test)?;
    println!("delta_d: {}", delta_d);
    let delta_ic50 = delta(&joined, "IC50", &re, &config.treatments.test)?;
    println!("delta_ic50: {}", delta_ic50);

    let mut delta_frames = [delta_ic50, delta_d];

    corr_frames.values_mut().for_each(|frame| {
        frame
            .sort_in_place(["Description"], false, false)
            .expect("error sorting corr frame");
    });

    delta_frames
        .par_iter_mut()
        .zip(["IC50".to_string(), "D".to_string()])
        .for_each(|(delta_frame, column_name)| {
            let file = File::create(format!("./csvs/rust_analysis_cetsa_{column_name}.csv"))
                .expect("failed to create csv");

            let _result = CsvWriter::new(file)
                .include_header(true)
                .with_separator(b',')
                .finish(delta_frame)
                .unwrap();

            let delta_name = format!("delta_{column_name}");
            let delta_mean_name = format!("{delta_name}_mean_{}", &config.treatments.test[0]);
            let std_delta_name = format!("delta_{column_name}_std_{}", &config.treatments.test[0]);
            let graphs_folder = format!("./graphs/{}/", &column_name);

            //remove proteins with high melt temperatures and thus unreliable curves
            let tempr_cutoff = config.temperatures[config.temperatures.len() - 2]
                .parse::<f64>()
                .expect("Error parsing tempearture to float");
            let mask = delta_frame[format!("IC50_mean").as_str()]
                .lt(tempr_cutoff)
                .unwrap()
                | delta_frame[format!("IC50_mean_sp2577").as_str()]
                    .lt(tempr_cutoff)
                    .unwrap();
            *delta_frame = filter_by_desc(delta_frame, &mask).unwrap();

            //get 10 random unique proteins and then retreive their data
            let sample = delta_frame["Description"]
                .unique()
                .unwrap()
                .sample_n(10, false, false, Some(1))
                .unwrap();
            //calc top and bottom 5% as significant hits
            let sig_up = delta_frame[delta_mean_name.as_str()]
                .gt(delta_frame[delta_mean_name.as_str()]
                    .f64()
                    .unwrap()
                    .std(1)
                    .unwrap()
                    * 2f64)
                .unwrap();
            let sig_down = delta_frame[delta_mean_name.as_str()]
                .lt(delta_frame[delta_mean_name.as_str()]
                    .f64()
                    .unwrap()
                    .std(1)
                    .unwrap()
                    * -2f64)
                .unwrap();
            let sig = &sig_up | &sig_down;
            let sig_up_frame = filter_by_desc(&delta_frame, &sig_up).unwrap();
            let sig_down_frame = filter_by_desc(&delta_frame, &sig_down).unwrap();
            let mut sig_frame = filter_by_desc(&delta_frame, &sig).unwrap();
            println!(
                "Significant {:?}",
                sig_frame
                    .select([
                        "gene",
                        "IC50_std",
                        delta_mean_name.as_str(),
                        std_delta_name.as_str()
                    ])
                    .unwrap()
            );

            let combined_frames: HashMap<String, DataFrame> = fitted_frames
                .iter()
                .map(|(treatment, fitted_frames)| -> (String, DataFrame) {
                    let combo_frame = fitted_frames
                        .join(
                            &corr_frames[treatment],
                            ["Description", "group"],
                            ["Description", "group"],
                            JoinArgs {
                                how: JoinType::Inner,
                                suffix: Some("_params".to_string()),
                                ..Default::default()
                            },
                        )
                        .expect("error combining corrected frame and filtered frame");
                    (treatment.clone(), combo_frame)
                })
                .collect();

            let total_combined = config.treatments.test.iter().fold(
                combined_frames[&config.treatments.control].clone(),
                |total_frame, treatment| -> DataFrame {
                    total_frame
                        .join(
                            &combined_frames[treatment],
                            ["Description", "group", "temp"],
                            ["Description", "group", "temp"],
                            JoinArgs {
                                how: JoinType::Inner,
                                suffix: Some(format!("_{}", treatment)),
                                ..Default::default()
                            },
                        )
                        .unwrap()
                },
            );

            let sample_mask = is_in(&total_combined["Description"], &sample).unwrap();
            let mut total_sample: DataFrame = total_combined.filter(&sample_mask).unwrap();

            //get the top up and down hits
            let up_mask =
                is_in(&total_combined["Description"], &sig_up_frame["Description"]).unwrap();
            let total_up = total_combined.filter(&up_mask).unwrap();
            let down_mask = is_in(
                &total_combined["Description"],
                &sig_down_frame["Description"],
            )
            .unwrap();
            let total_down = total_combined.filter(&down_mask).unwrap();

            println!("Plotting");
            config.treatments.test.iter().for_each(|treatment| {
                let y_control = total_combined["corr_fc"]
                    .f64()
                    .unwrap()
                    .into_no_null_iter()
                    .collect();
                let y_test = total_combined[format!("corr_fc_{}", treatment).as_str()]
                    .f64()
                    .unwrap()
                    .into_no_null_iter()
                    .collect();
                let x: Vec<f64> = total_combined["temp"]
                    .f64()
                    .unwrap()
                    .into_no_null_iter()
                    .collect();

                let mut plot = Plot::new();

                for (y_data, name) in (vec![y_control, y_test])
                    .into_iter()
                    .zip(vec![config.treatments.control.clone(), treatment.clone()])
                {
                    let trace = BoxPlot::new_xy(x.clone(), y_data).name(name);
                    plot.add_trace(trace);
                }
                let layout = Layout::new()
                    .box_mode(BoxMode::Group)
                    .x_axis(Axis::new().title(Title::new("Temperature (deg C)")))
                    .y_axis(Axis::new().title(Title::new("Normalized Abundance")));
                plot.set_layout(layout);
                plot.write_html(PathBuf::from(
                    graphs_folder.clone() + format!("norm/overview-{}.html", treatment).as_str(),
                ));
            });

            config.treatments.test.iter().for_each(|treatment| {
                group_bargraph(
                    &total_combined,
                    "fc",
                    &(graphs_folder.clone()
                        + format!("norm/group_pre_correction_{treatment}.html").as_str()),
                    &config.treatments.control,
                    treatment,
                )
                .unwrap();
                group_bargraph(
                    &total_combined,
                    "corr_fc",
                    &(graphs_folder.clone()
                        + format!("norm/group_post_correction_{treatment}.html").as_str()),
                    &config.treatments.control,
                    treatment,
                )
                .unwrap();
            });

            config.treatments.test.iter().for_each(|treatment| {
                let delta = delta_frame[format!("{delta_name}_{treatment}").as_str()]
                    .f64()
                    .unwrap()
                    .into_no_null_iter()
                    .collect();
                let mut plot = Plot::new();
                let trace = Histogram::new(delta);
                let layout = Layout::new()
                    .x_axis(
                        Axis::new().title(Title::new(
                            format!(
                                "Delta IC50({} - {})",
                                treatment.to_uppercase(),
                                config.treatments.control.to_uppercase()
                            )
                            .as_str(),
                        )),
                    )
                    .y_axis(Axis::new().title(Title::new("Count")));
                plot.set_layout(layout);
                plot.add_trace(trace);
                plot.write_html(PathBuf::from(format!(
                    "{graphs_folder}/norm/delta_spread_{treatment}.html"
                )));
            });
            {
                let std = delta_frame["IC50_std"]
                    .f64()
                    .unwrap()
                    .into_no_null_iter()
                    .collect();
                let mut plot = Plot::new();
                let trace = Histogram::new(std);
                let layout = Layout::new()
                    .x_axis(Axis::new().title(Title::new("std dev of IC50 across replicates")))
                    .y_axis(Axis::new().title(Title::new("count")));
                plot.set_layout(layout);
                plot.add_trace(trace);
                plot.write_html(PathBuf::from(graphs_folder.clone() + "norm/IC50_std.html"));
            }
            for (frame, direction) in vec![total_up, total_down, total_sample]
                .into_iter()
                .zip(vec!["up", "down", "random_sample"])
            {
                println!("{direction} frame: {frame}");
                config.treatments.test.iter().for_each(|treatment| {
                    frame
                        .group_by(["Description"])
                        .unwrap()
                        .apply(|mut sub_frame| {
                            sub_frame.sort_in_place(["temp"], false, false).unwrap();

                            let x: Vec<f64> = sub_frame["temp"]
                                .f64()
                                .unwrap()
                                .into_no_null_iter()
                                .collect();
                            let y_control: Vec<f64> = sub_frame["corr_fc"]
                                .f64()
                                .unwrap()
                                .into_no_null_iter()
                                .collect();

                            let opacity = 0.75;

                            let name;
                            if let AnyValue::String(valid) =
                                sub_frame["Description"].str().unwrap().get_any_value(0)?
                            {
                                name = re.replace(valid, "$gene").to_string();
                            } else {
                                panic!("Description did not contain valid Utf8");
                            }

                            let b_s: Vec<f64> =
                                sub_frame["B"].f64().unwrap().into_no_null_iter().collect();
                            let c_s: Vec<f64> =
                                sub_frame["C"].f64().unwrap().into_no_null_iter().collect();
                            let d_s: Vec<f64> =
                                sub_frame["D"].f64().unwrap().into_no_null_iter().collect();

                            let mut plot = Plot::new();

                            let x_fit = linspace!(
                                config.temperatures[0]
                                    .parse::<i32>()
                                    .expect("error parsing temperature"),
                                config
                                    .temperatures
                                    .last()
                                    .unwrap()
                                    .parse::<i32>()
                                    .expect("error parsing temperature"),
                                1000
                            );
                            for ((b, c, d), color) in izip!(b_s, c_s, d_s).step_by(5).zip([
                                NamedColor::LightBlue,
                                NamedColor::Blue,
                                NamedColor::DarkBlue,
                            ]) {
                                let mut y_fit = Vec::new();
                                for x in &x_fit {
                                    y_fit.push(optimal_data_calc(*x, &vec![b, c, d]));
                                }
                                let fit_trace_control = Scatter::new(x_fit.clone(), y_fit)
                                    .mode(Mode::Lines)
                                    .line(Line::new().color(color))
                                    .show_legend(false)
                                    .opacity(opacity);
                                plot.add_trace(fit_trace_control);
                            }

                            let control_name = format!("{} {}", &name, config.treatments.control);
                            let dot_trace_control = Scatter::new(x.clone(), y_control)
                                .mode(Mode::Markers)
                                .marker(Marker::new().color(color::NamedColor::Blue))
                                .name(&control_name)
                                .opacity(opacity);
                            plot.add_trace(dot_trace_control);

                            let y_test: Vec<f64> = sub_frame
                                [format!("corr_fc_{}", treatment).as_str()]
                            .f64()
                            .unwrap()
                            .into_no_null_iter()
                            .collect();

                            let b_s: Vec<f64> = sub_frame[format!("B_{}", treatment).as_str()]
                                .f64()
                                .unwrap()
                                .into_no_null_iter()
                                .collect();
                            let c_s: Vec<f64> = sub_frame[format!("C_{}", treatment).as_str()]
                                .f64()
                                .unwrap()
                                .into_no_null_iter()
                                .collect();
                            let d_s: Vec<f64> = sub_frame[format!("D_{}", treatment).as_str()]
                                .f64()
                                .unwrap()
                                .into_no_null_iter()
                                .collect();

                            for ((b, c, d), color) in izip!(b_s, c_s, d_s).step_by(5).zip([
                                NamedColor::PaleVioletRed,
                                NamedColor::Red,
                                NamedColor::DarkRed,
                            ]) {
                                let mut y_fit = Vec::new();
                                for x in &x_fit {
                                    y_fit.push(optimal_data_calc(*x, &vec![b, c, d]));
                                }
                                let fit_trace_test = Scatter::new(x_fit.clone(), y_fit)
                                    .mode(Mode::Lines)
                                    .line(Line::new().color(color))
                                    .show_legend(false)
                                    .opacity(opacity);
                                plot.add_trace(fit_trace_test);
                            }

                            let name_test = format!("{} {}", &name, treatment);
                            let dot_trace = Scatter::new(x.clone(), y_test)
                                .mode(Mode::Markers)
                                .marker(Marker::new().color(color::NamedColor::Red))
                                .name(&name_test)
                                .opacity(opacity);

                            let path = format!(
                                "{}fitted/{}/{}-{}.html",
                                graphs_folder.clone(),
                                direction,
                                name,
                                treatment
                            );
                            let layout = Layout::new()
                                .title(Title::new(&name))
                                .x_axis(Axis::new().title(Title::new("Temperature (deg C)")))
                                .y_axis(Axis::new().title(Title::new("Normalized Abundance")));
                            plot.set_layout(layout);
                            plot.add_trace(dot_trace);
                            plot.write_html(PathBuf::from(path));
                            Ok(sub_frame)
                        })
                        .unwrap();
                });
            }
            println!("Saving");

            let file = File::create(format!(
                "./csvs/rust_analysis_cetsa_significant_{column_name}.csv"
            ))
            .expect("failed to create csv");

            let _result = CsvWriter::new(file)
                .include_header(true)
                .with_separator(b',')
                .finish(&mut sig_frame)
                .unwrap();
        });

    Ok(())
}
