# ============================================================
# 01_prepare_features.py
#
# Ti-Zr Transfer Learning Feature Preparation
#
# Main functions:
#
# 1. Automatically scan alloy-system folders and temperature folders
# 2. Automatically identify elemental composition columns: xxx(wt.%)
# 3. Convert wt.% to mole fraction
# 4. Generate Magpie descriptors
# 5. Generate composition-derived features
# 6. StandardScaler fitted using Ti-domain data only
# 6a. Temperature standardized with Ti-domain mean and standard deviation
# 7. PCA fitted using Ti-domain data only
# 8. Transform Zr-domain data using the Ti-fitted scaler and PCA
# 9. Save processed datasets and preprocessing objects
#
# ============================================================

import argparse
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from pymatgen.core import Composition, Element
from matminer.featurizers.composition import ElementProperty

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ============================================================
# 1. Basic settings
# ============================================================

TARGET = "dG(J/mol)"
SYSTEM_COL = "System"
TEMPERATURE_COL = "Temperature(K)"

# Standardized temperature used as the final DNN input.
# Fitted with Ti-domain statistics only, then applied to the Zr domain.
TEMPERATURE_SCALED_COL = "Temperature_scaled"

RANDOM_STATE = 42


# ============================================================
# 2. Command-line arguments
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "Prepare composition descriptors and PCA features for Ti-to-Zr transfer learning."
        )
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help=(
            "Directory containing alloy-system folders. "
            "Each alloy-system folder should contain temperature subfolders such as 100K, 200K, etc."
        )
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help=(
            "Directory used to save processed datasets and preprocessing objects."
        )
    )

    return parser.parse_args()


# ============================================================
# 3. Temperature-folder parser
# ============================================================

def parse_temperature(folder_name):

    """
    Convert folder names such as:

        100K
        200K
        300.0K

    into numerical temperatures.

    Returns
    -------
    float or None
    """

    match = re.fullmatch(
        r"\s*([-+]?\d*\.?\d+)\s*[Kk]\s*",
        str(folder_name)
    )

    if match is None:
        return None

    return float(
        match.group(1)
    )


# ============================================================
# 4. Automatically load all raw CSV files
# ============================================================

def load_data(data_dir):

    """
    Automatically scans:

        data_dir/
            alloy_system_1/
                100K/
                    *.csv
                200K/
                    *.csv

            alloy_system_2/
                100K/
                    *.csv
                ...

    No specific alloy-system names are hard-coded.

    The name of the first-level directory is stored in the
    'System' column.
    """

    all_data = []

    print("\n========================================")
    print("Scanning raw thermodynamic data")
    print("========================================")

    system_dirs = sorted(
        [
            path
            for path in data_dir.iterdir()
            if path.is_dir()
        ],
        key=lambda x: x.name
    )

    if len(system_dirs) == 0:

        raise ValueError(
            f"No alloy-system directories were found in: {data_dir}"
        )

    total_files = 0
    total_samples = 0

    for system_path in system_dirs:

        system_name = system_path.name

        system_file_count = 0
        system_sample_count = 0

        temperature_dirs = sorted(
            [
                path
                for path in system_path.iterdir()
                if path.is_dir()
            ],
            key=lambda x: x.name
        )

        for temp_dir in temperature_dirs:

            temperature = parse_temperature(
                temp_dir.name
            )

            if temperature is None:
                continue

            csv_files = sorted(
                temp_dir.glob("*.csv")
            )

            for csv_file in csv_files:

                try:

                    df = pd.read_csv(
                        csv_file
                    )

                except Exception as exc:

                    print(
                        f"[Warning] Failed to read "
                        f"{csv_file}: {exc}"
                    )

                    continue

                df.columns = (
                    df.columns
                    .astype(str)
                    .str.strip()
                )

                df[SYSTEM_COL] = system_name

                df[TEMPERATURE_COL] = temperature

                all_data.append(
                    df
                )

                system_file_count += 1
                system_sample_count += len(df)

                total_files += 1
                total_samples += len(df)

        if system_file_count > 0:

            print(
                f"{system_name:<40}"
                f"{system_file_count:>5} files   "
                f"{system_sample_count:>8} samples"
            )

    if len(all_data) == 0:

        raise ValueError(
            "No valid CSV data were found."
        )

    data = pd.concat(
        all_data,
        ignore_index=True,
        sort=False
    )

    print("\n========================================")
    print("Data loading completed")
    print("========================================")

    print(
        "Number of detected systems:",
        data[SYSTEM_COL].nunique()
    )

    print(
        "Total CSV files:",
        total_files
    )

    print(
        "Total samples:",
        total_samples
    )

    print(
        "Combined dataframe shape:",
        data.shape
    )

    return data


# ============================================================
# 5. Identify elemental wt.% columns
# ============================================================

def get_element_columns(data):

    """
    Automatically identifies columns with the format:

        Ti(wt.%)
        Zr(wt.%)
        Nb(wt.%)
        Mo(wt.%)
        ...
    """

    element_columns = []

    for col in data.columns:

        col_str = str(
            col
        ).strip()

        if col_str.endswith(
            "(wt.%)"
        ):

            element_columns.append(
                col_str
            )

    if len(element_columns) == 0:

        raise ValueError(
            "No elemental composition columns ending with '(wt.%)' were found."
        )

    print(
        "\nDetected elemental columns:"
    )

    for col in element_columns:

        print(
            "  ",
            col
        )

    return element_columns


# ============================================================
# 6. Extract element symbols
# ============================================================

def get_elements_from_columns(element_columns):

    elements = []

    for col in element_columns:

        element = (
            col
            .replace(
                "(wt.%)",
                ""
            )
            .strip()
        )

        elements.append(
            element
        )

    return elements


# ============================================================
# 7. wt.% -> mole fraction
# ============================================================

def wt_to_mole_fraction(
    row,
    element_columns
):

    mol = {}

    for col in element_columns:

        element = (
            col
            .replace(
                "(wt.%)",
                ""
            )
            .strip()
        )

        value = pd.to_numeric(
            row.get(
                col,
                np.nan
            ),
            errors="coerce"
        )

        if pd.isna(value):
            continue

        if value <= 0:
            continue

        atomic_mass = float(
            Element(
                element
            ).atomic_mass
        )

        mol[element] = (
            float(value)
            /
            atomic_mass
        )

    if len(mol) == 0:

        return {}

    total_mol = sum(
        mol.values()
    )

    mole_fraction = {

        element:
            amount / total_mol

        for element, amount
        in mol.items()
    }

    return mole_fraction


# ============================================================
# 8. Build pymatgen Composition
# ============================================================

def make_composition(
    row,
    element_columns
):

    fractions = wt_to_mole_fraction(
        row,
        element_columns
    )

    if len(fractions) == 0:

        return None

    return Composition(
        fractions
    )


# ============================================================
# 9. Composition-derived features
# ============================================================

def generate_composition_features(
    data,
    element_columns
):

    """
    Generate composition-related descriptors.

    Features include:

    1. wt.% values
    2. mole fractions
    3. matrix-element indicators and the corresponding mole fraction
    4. selected log-ratio features
    5. selected binary interaction terms
    6. selected ternary interaction terms
    7. mixing entropy
    8. element-presence flags
    """

    print("\n========================================")
    print("Generating composition features")
    print("========================================")

    data = data.copy()

    elements = get_elements_from_columns(
        element_columns
    )

    print(
        "Elements used in feature construction:",
        elements
    )

    # --------------------------------------------------------
    # 9.1 wt.% features
    # --------------------------------------------------------

    print(
        "Generating wt.% features..."
    )

    for element in elements:

        source_col = (
            element
            +
            "(wt.%)"
        )

        data[
            element
            +
            "_wt%"
        ] = (

            pd.to_numeric(
                data[
                    source_col
                ],
                errors="coerce"
            )

            .fillna(
                0.0
            )

        )

    # --------------------------------------------------------
    # 9.2 Mole fractions
    # --------------------------------------------------------

    print(
        "Generating mole fractions..."
    )

    mole_fraction_columns = []

    for element in elements:

        col = (
            element
            +
            "_fraction"
        )

        mole_fraction_columns.append(
            col
        )

        data[
            col
        ] = 0.0

    for idx, row in data.iterrows():

        fractions = wt_to_mole_fraction(
            row,
            element_columns
        )

        for element, value in fractions.items():

            col = (
                element
                +
                "_fraction"
            )

            if col in data.columns:

                data.at[
                    idx,
                    col
                ] = value

    # --------------------------------------------------------
    # 9.3 Matrix element
    # --------------------------------------------------------

    print(
        "Generating matrix-element features..."
    )

    matrix_element = (

        data[
            mole_fraction_columns
        ]

        .idxmax(
            axis=1
        )

        .str.replace(
            "_fraction",
            "",
            regex=False
        )

    )

    data[
        "matrix_element"
    ] = matrix_element

    for element in elements:

        data[
            "matrix_"
            +
            element
        ] = (

            matrix_element
            .eq(
                element
            )
            .astype(
                int
            )

        )

    data[
        "matrix_fraction"
    ] = (

        data[
            mole_fraction_columns
        ]

        .max(
            axis=1
        )

    )

    # --------------------------------------------------------
    # 9.4 Log-ratio features
    # --------------------------------------------------------

    print(
        "Generating log-ratio features..."
    )

    eps = 1e-12

    ratio_pairs = [

        ("Ti", "Zr"),

        ("Zr", "Ti"),

        ("Mo", "Ti"),

        ("Mo", "Zr"),

        ("Nb", "Ti"),

        ("Nb", "Zr"),

        ("Ta", "Ti"),

        ("Sn", "Ti"),

        ("Cr", "Ti")

    ]

    for a, b in ratio_pairs:

        a_col = (
            a
            +
            "_fraction"
        )

        b_col = (
            b
            +
            "_fraction"
        )

        if (
            a_col in data.columns
            and
            b_col in data.columns
        ):

            feature_name = (
                f"log_{a}_{b}_ratio"
            )

            data[
                feature_name
            ] = np.log(

                (
                    data[
                        a_col
                    ]
                    +
                    eps
                )

                /

                (
                    data[
                        b_col
                    ]
                    +
                    eps
                )

            )

    # --------------------------------------------------------
    # 9.5 Binary interaction features
    # --------------------------------------------------------

    print(
        "Generating binary interaction features..."
    )

    binary_pairs = [

        ("Ti", "Zr"),

        ("Ti", "Mo"),

        ("Ti", "Nb"),

        ("Ti", "Ta"),

        ("Ti", "Sn"),

        ("Ti", "Cr"),

        ("Zr", "Mo"),

        ("Zr", "Nb"),

        ("Nb", "Mo"),

        ("Nb", "Ta"),

        ("Mo", "Sn")

    ]

    for a, b in binary_pairs:

        a_col = (
            a
            +
            "_fraction"
        )

        b_col = (
            b
            +
            "_fraction"
        )

        if (
            a_col in data.columns
            and
            b_col in data.columns
        ):

            feature_name = (
                f"{a}_{b}_product"
            )

            data[
                feature_name
            ] = (

                data[
                    a_col
                ]
                *
                data[
                    b_col
                ]

            )

    # --------------------------------------------------------
    # 9.6 Ternary interaction features
    # --------------------------------------------------------

    print(
        "Generating ternary interaction features..."
    )

    ternary_pairs = [

        ("Ti", "Zr", "Mo"),

        ("Ti", "Nb", "Zr"),

        ("Ti", "Nb", "Mo"),

        ("Ti", "Nb", "Ta"),

        ("Zr", "Nb", "Mo")

    ]

    for a, b, c in ternary_pairs:

        a_col = (
            a
            +
            "_fraction"
        )

        b_col = (
            b
            +
            "_fraction"
        )

        c_col = (
            c
            +
            "_fraction"
        )

        if (
            a_col in data.columns
            and
            b_col in data.columns
            and
            c_col in data.columns
        ):

            feature_name = (
                f"{a}_{b}_{c}_product"
            )

            data[
                feature_name
            ] = (

                data[
                    a_col
                ]
                *
                data[
                    b_col
                ]
                *
                data[
                    c_col
                ]

            )

    # --------------------------------------------------------
    # 9.7 Mixing entropy
    # --------------------------------------------------------

    print(
        "Calculating mixing entropy..."
    )

    entropy_term = np.zeros(
        len(
            data
        ),
        dtype=float
    )

    for element in elements:

        x = (

            data[
                element
                +
                "_fraction"
            ]

            .to_numpy(
                dtype=float
            )

        )

        entropy_term += (

            x
            *
            np.log(
                x
                +
                eps
            )

        )

    data[
        "mixing_entropy"
    ] = (
        -entropy_term
    )

    # --------------------------------------------------------
    # 9.8 Element-presence flags
    # --------------------------------------------------------

    print(
        "Generating element-presence flags..."
    )

    important_elements = [

        "Ti",

        "Zr",

        "Nb",

        "Mo",

        "Ta",

        "Sn",

        "Cr",

        "V",

        "Fe"

    ]

    for element in important_elements:

        fraction_col = (
            element
            +
            "_fraction"
        )

        flag_col = (
            "contains_"
            +
            element
        )

        if fraction_col in data.columns:

            data[
                flag_col
            ] = (

                data[
                    fraction_col
                ]

                .gt(
                    0
                )

                .astype(
                    int
                )

            )

        else:

            data[
                flag_col
            ] = 0



    print(
        "Composition features completed."
    )

    return data


# ============================================================
# 10. Automatically determine Ti and Zr domains
# ============================================================

def identify_domain(
    system_name
):

    """
    Assign each alloy system to the Ti or Zr domain based on
    the leading matrix label in the system identifier.

    Examples of accepted generic labels:

        Ti-...
        Zr-...

    No specific alloy-system names are hard-coded.
    """

    name = str(
        system_name
    ).strip()

    if re.match(
        r"^Ti(?:[-_]|$)",
        name,
        flags=re.IGNORECASE
    ):

        return "Ti"

    if re.match(
        r"^Zr(?:[-_]|$)",
        name,
        flags=re.IGNORECASE
    ):

        return "Zr"

    return "Unknown"


# ============================================================
# 11. Build Magpie descriptors
# ============================================================

def generate_magpie_features(
    data,
    element_columns
):

    print("\n========================================")
    print("Generating Magpie descriptors")
    print("========================================")

    data = data.copy()

    compositions = []

    valid_indices = []

    for idx, row in data.iterrows():

        composition = make_composition(
            row,
            element_columns
        )

        if composition is None:
            continue

        compositions.append(
            composition
        )

        valid_indices.append(
            idx
        )

    data = (

        data.loc[
            valid_indices
        ]

        .copy()

        .reset_index(
            drop=True
        )

    )

    composition_series = pd.Series(
        compositions,
        name="composition"
    )

    magpie = ElementProperty.from_preset(
        "magpie"
    )

    magpie_df = magpie.featurize_dataframe(

        pd.DataFrame(
            {
                "composition":
                    composition_series
            }
        ),

        col_id="composition",

        ignore_errors=True

    )

    magpie_columns = [

        col

        for col in magpie_df.columns

        if col != "composition"

    ]

    magpie_df[
        magpie_columns
    ] = (

        magpie_df[
            magpie_columns
        ]

        .apply(
            pd.to_numeric,
            errors="coerce"
        )

        .replace(
            [
                np.inf,
                -np.inf
            ],
            np.nan
        )

    )

    valid_mask = (

        ~magpie_df[
            magpie_columns
        ]

        .isna()

        .any(
            axis=1
        )

    )

    data = (

        data.loc[
            valid_mask.values
        ]

        .reset_index(
            drop=True
        )

    )

    magpie_df = (

        magpie_df.loc[
            valid_mask
        ]

        .reset_index(
            drop=True
        )

    )

    for col in magpie_columns:

        data[
            col
        ] = magpie_df[
            col
        ].values

    print(
        "Number of Magpie descriptors:",
        len(
            magpie_columns
        )
    )

    print(
        "Samples after Magpie validation:",
        len(
            data
        )
    )

    return (
        data,
        magpie_columns
    )


# ============================================================
# 12. Main workflow
# ============================================================

def main():

    args = parse_arguments()

    data_dir = Path(
        args.data_dir
    ).expanduser().resolve()

    output_dir = Path(
        args.output_dir
    ).expanduser().resolve()

    if not data_dir.exists():

        raise FileNotFoundError(
            f"Input data directory does not exist: "
            f"{data_dir}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n========================================")
    print("Ti-Zr feature preparation")
    print("========================================")

    print(
        "Input directory:",
        data_dir
    )

    print(
        "Output directory:",
        output_dir
    )

    # ========================================================
    # 12.1 Load raw data
    # ========================================================

    data = load_data(
        data_dir
    )

    # ========================================================
    # 12.2 Element columns
    # ========================================================

    element_columns = get_element_columns(
        data
    )

    # ========================================================
    # 12.3 Magpie descriptors
    # ========================================================

    data, magpie_columns = (

        generate_magpie_features(
            data,
            element_columns
        )

    )

    # ========================================================
    # 12.4 Composition-derived features
    # ========================================================

    data = generate_composition_features(
        data,
        element_columns
    )

    # ========================================================
    # 12.5 Target
    # ========================================================

    print("\n========================================")
    print("Processing target")
    print("========================================")

    if TARGET not in data.columns:

        raise ValueError(
            f"Required target column "
            f"'{TARGET}' was not found."
        )

    data[
        TARGET
    ] = pd.to_numeric(
        data[
            TARGET
        ],
        errors="coerce"
    )

    data = (

        data

        .dropna(
            subset=[
                TARGET
            ]
        )

        .reset_index(
            drop=True
        )

    )

    print(
        "Target:",
        TARGET
    )

    # ========================================================
    # 12.6 Automatic domain assignment
    # ========================================================

    print("\n========================================")
    print("Assigning Ti and Zr domains")
    print("========================================")

    data[
        "Domain"
    ] = (

        data[
            SYSTEM_COL
        ]

        .apply(
            identify_domain
        )

    )

    unknown_systems = sorted(

        data.loc[
            data[
                "Domain"
            ]
            ==
            "Unknown",
            SYSTEM_COL
        ]

        .astype(
            str
        )

        .unique()

    )

    if len(
        unknown_systems
    ) > 0:

        print(
            "\n[Warning] The following systems "
            "could not be assigned automatically:"
        )

        for system in unknown_systems:

            print(
                "  ",
                system
            )

        print(
            "These samples will be excluded."
        )

        data = (

            data[
                data[
                    "Domain"
                ]
                !=
                "Unknown"
            ]

            .copy()

            .reset_index(
                drop=True
            )

        )

    Ti = (

        data[
            data[
                "Domain"
            ]
            ==
            "Ti"
        ]

        .copy()

        .reset_index(
            drop=True
        )

    )

    Zr = (

        data[
            data[
                "Domain"
            ]
            ==
            "Zr"
        ]

        .copy()

        .reset_index(
            drop=True
        )

    )

    if len(
        Ti
    ) == 0:

        raise ValueError(
            "No Ti-domain samples were detected."
        )

    if len(
        Zr
    ) == 0:

        raise ValueError(
            "No Zr-domain samples were detected."
        )

    print(
        "Ti-domain samples:",
        len(
            Ti
        )
    )

    print(
        "Zr-domain samples:",
        len(
            Zr
        )
    )

    print(
        "Ti-domain systems:",
        Ti[
            SYSTEM_COL
        ].nunique()
    )

    print(
        "Zr-domain systems:",
        Zr[
            SYSTEM_COL
        ].nunique()
    )

    # ========================================================
    # 12.7 Feature collection
    # ========================================================

    composition_features = [

        col

        for col in data.columns

        if
        (
            "_wt%" in col

            or
            "_fraction" in col

            or
            "matrix_" in col

            or
            "log_" in col

            or
            "_product" in col

            or
            "entropy" in col

            or
            "contains_" in col

        )

        and
        col != "matrix_element"

    ]

    features = (

        list(
            magpie_columns
        )

        +
        list(
            composition_features
        )

    )

    # Remove duplicated feature names while preserving order

    features = list(
        dict.fromkeys(
            features
        )
    )

    print("\n========================================")
    print("Feature summary")
    print("========================================")

    print(
        "Magpie features:",
        len(
            magpie_columns
        )
    )

    print(
        "Composition-derived features:",
        len(
            composition_features
        )
    )

    print(
        "Total features:",
        len(
            features
        )
    )

    joblib.dump(
        features,
        output_dir
        /
        "columns.pkl"
    )

    # ========================================================
    # 12.8 Numeric-feature validation
    # ========================================================

    for col in features:

        Ti[
            col
        ] = pd.to_numeric(
            Ti[
                col
            ],
            errors="coerce"
        )

        Zr[
            col
        ] = pd.to_numeric(
            Zr[
                col
            ],
            errors="coerce"
        )

    Ti = Ti.replace(
        [
            np.inf,
            -np.inf
        ],
        np.nan
    )

    Zr = Zr.replace(
        [
            np.inf,
            -np.inf
        ],
        np.nan
    )

    Ti = (

        Ti

        .dropna(
            subset=
                features
        )

        .reset_index(
            drop=True
        )

    )

    Zr = (

        Zr

        .dropna(
            subset=
                features
        )

        .reset_index(
            drop=True
        )

    )

    print(
        "Ti samples after feature validation:",
        len(
            Ti
        )
    )

    print(
        "Zr samples after feature validation:",
        len(
            Zr
        )
    )

    # ========================================================
    # 12.8.1 Temperature standardization
    #
    # IMPORTANT:
    # Fit using Ti-domain data only, consistent with the
    # StandardScaler and PCA steps. The Ti-domain mean and
    # standard deviation are then applied unchanged to the
    # Zr-domain temperatures.
    # ========================================================

    print("\n========================================")
    print("Temperature standardization")
    print("Fitting on Ti-domain data only")
    print("========================================")

    temperature_scaler = StandardScaler()

    T_Ti_scaled = temperature_scaler.fit_transform(

        Ti[
            [TEMPERATURE_COL]
        ].to_numpy(
            dtype=float
        )

    ).ravel()

    T_Zr_scaled = temperature_scaler.transform(

        Zr[
            [TEMPERATURE_COL]
        ].to_numpy(
            dtype=float
        )

    ).ravel()

    print(
        "Ti-domain mean temperature (K):",
        float(
            temperature_scaler.mean_[
                0
            ]
        )
    )

    print(
        "Ti-domain temperature standard deviation (K):",
        float(
            temperature_scaler.scale_[
                0
            ]
        )
    )

    print(
        "Ti-domain scaled temperature range:",
        float(
            T_Ti_scaled.min()
        ),
        "to",
        float(
            T_Ti_scaled.max()
        )
    )

    joblib.dump(
        temperature_scaler,
        output_dir
        /
        "temperature_scaler.pkl"
    )

    # ========================================================
    # 12.9 StandardScaler
    #
    # IMPORTANT:
    # Fit using Ti-domain data only.
    # ========================================================

    print("\n========================================")
    print("StandardScaler")
    print("Fitting on Ti-domain data only")
    print("========================================")

    scaler = StandardScaler()

    X_Ti = scaler.fit_transform(

        Ti[
            features
        ]

    )

    X_Zr = scaler.transform(

        Zr[
            features
        ]

    )

    joblib.dump(
        scaler,
        output_dir
        /
        "scaler.pkl"
    )

    # ========================================================
    # 12.10 PCA
    #
    # IMPORTANT:
    # Fit using Ti-domain data only.
    # ========================================================

    print("\n========================================")
    print("PCA")
    print("Fitting on Ti-domain data only")
    print("========================================")

    pca = PCA(
        n_components=0.95,
        random_state=
            RANDOM_STATE
    )

    X_Ti_pca = pca.fit_transform(
        X_Ti
    )

    X_Zr_pca = pca.transform(
        X_Zr
    )

    pca_columns = [

        "PC"
        +
        str(
            i + 1
        )

        for i in range(
            X_Ti_pca.shape[
                1
            ]
        )

    ]

    print(
        "Original feature dimension:",
        len(
            features
        )
    )

    print(
        "PCA dimension:",
        len(
            pca_columns
        )
    )

    print(
        "Cumulative explained variance:",
        pca.explained_variance_ratio_.sum()
    )

    joblib.dump(
        pca,
        output_dir
        /
        "PCA.pkl"
    )

    joblib.dump(
        pca_columns,
        output_dir
        /
        "pca_columns.pkl"
    )

    joblib.dump(
        magpie_columns,
        output_dir
        /
        "magpie_columns.pkl"
    )

    joblib.dump(
        element_columns,
        output_dir
        /
        "element_columns.pkl"
    )

    # ========================================================
    # 12.11 PCA-space dataset
    # ========================================================

    Ti_pca = pd.DataFrame(
        X_Ti_pca,
        columns=
            pca_columns
    )

    Ti_pca[
        SYSTEM_COL
    ] = Ti[
        SYSTEM_COL
    ].values

    Ti_pca[
        "Domain"
    ] = "Ti"

    Zr_pca = pd.DataFrame(
        X_Zr_pca,
        columns=
            pca_columns
    )

    Zr_pca[
        SYSTEM_COL
    ] = Zr[
        SYSTEM_COL
    ].values

    Zr_pca[
        "Domain"
    ] = "Zr"

    PCA_space = pd.concat(
        [
            Ti_pca,
            Zr_pca
        ],
        ignore_index=True
    )

    PCA_space.to_csv(
        output_dir
        /
        "PCA_space_all.csv",
        index=False,
        encoding="utf-8-sig"
    )



    # ========================================================
    # 12.12 Mahalanobis distance
    # ========================================================

    print("\n========================================")
    print("Calculating PCA-domain distance")
    print("========================================")

    Ti_center = np.mean(
        X_Ti_pca,
        axis=0
    )

    Ti_cov = np.cov(
        X_Ti_pca,
        rowvar=False
    )

    Ti_cov_inv = np.linalg.pinv(

        np.atleast_2d(
            Ti_cov
        )

    )

    distance_results = []

    for system in sorted(

        Zr[
            SYSTEM_COL
        ].unique()

    ):

        system_mask = (

            Zr[
                SYSTEM_COL
            ]

            .astype(
                str
            )

            .eq(
                str(
                    system
                )
            )

            .to_numpy()

        )

        X_system = X_Zr_pca[
            system_mask
        ]

        distances = []

        for x in X_system:

            diff = (
                x
                -
                Ti_center
            )

            distance = np.sqrt(

                diff

                .dot(
                    Ti_cov_inv
                )

                .dot(
                    diff
                )

            )

            distances.append(
                distance
            )

        if len(
            distances
        ) == 0:

            continue

        distance_results.append(
            {

                SYSTEM_COL:
                    system,

                "Samples":
                    len(
                        distances
                    ),

                "Mean_Mahalanobis":
                    float(
                        np.mean(
                            distances
                        )
                    ),

                "Max_Mahalanobis":
                    float(
                        np.max(
                            distances
                        )
                    )

            }
        )

    distance_df = pd.DataFrame(
        distance_results
    )

    distance_df.to_csv(
        output_dir
        /
        "PCA_domain_distance.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 12.13 Save composition features
    # ========================================================

    composition_columns = [

        SYSTEM_COL

    ]

    composition_columns += [

        col

        for col in data.columns

        if
        (
            "_wt%" in col

            or
            "_fraction" in col

            or
            "matrix_" in col

            or
            "log_" in col

            or
            "_product" in col

            or
            "entropy" in col

            or
            "contains_" in col

        )

        and
        col != "matrix_element"

    ]

    composition_columns = list(
        dict.fromkeys(
            composition_columns
        )
    )

    composition_df = data[
        composition_columns
    ].copy()

    composition_df.to_csv(
        output_dir
        /
        "composition_features_all.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 12.14 Save PCA datasets for machine learning
    # ========================================================

    Ti_PCA_out = pd.DataFrame(
        X_Ti_pca,
        columns=
            pca_columns
    )

    Ti_PCA_out.insert(
        0,
        SYSTEM_COL,
        Ti[
            SYSTEM_COL
        ].values
    )

    Ti_PCA_out[
        TEMPERATURE_COL
    ] = Ti[
        TEMPERATURE_COL
    ].values

    Ti_PCA_out[
        TEMPERATURE_SCALED_COL
    ] = T_Ti_scaled

    Ti_PCA_out[
        TARGET
    ] = Ti[
        TARGET
    ].values

    Zr_PCA_out = pd.DataFrame(
        X_Zr_pca,
        columns=
            pca_columns
    )

    Zr_PCA_out.insert(
        0,
        SYSTEM_COL,
        Zr[
            SYSTEM_COL
        ].values
    )

    Zr_PCA_out[
        TEMPERATURE_COL
    ] = Zr[
        TEMPERATURE_COL
    ].values

    Zr_PCA_out[
        TEMPERATURE_SCALED_COL
    ] = T_Zr_scaled

    Zr_PCA_out[
        TARGET
    ] = Zr[
        TARGET
    ].values

    Ti_PCA_out.to_csv(
        output_dir
        /
        "Ti_train_dataset_PCA.csv",
        index=False,
        encoding="utf-8-sig"
    )

    Zr_PCA_out.to_csv(
        output_dir
        /
        "Zr_dataset_PCA.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 12.15 Save feature datasets
    # ========================================================

    Ti_features = Ti[

        features

        +

        [
            TEMPERATURE_COL,
            TARGET
        ]

    ].copy()

    Zr_features = Zr[

        features

        +

        [
            TEMPERATURE_COL,
            TARGET
        ]

    ].copy()

    Ti_features.to_csv(
        output_dir
        /
        "Ti_train_dataset.csv",
        index=False,
        encoding="utf-8-sig"
    )

    Zr_features.to_csv(
        output_dir
        /
        "Zr_dataset.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 12.16 Final summary
    # ========================================================

    print("\n========================================")
    print("Feature preparation completed")
    print("========================================")

    print(
        "Ti-domain samples:",
        len(
            Ti
        )
    )

    print(
        "Zr-domain samples:",
        len(
            Zr
        )
    )

    print(
        "Magpie descriptors:",
        len(
            magpie_columns
        )
    )

    print(
        "Features:",
        len(
            features
        )
    )

    print(
        "PCA components:",
        len(
            pca_columns
        )
    )

    print(
        "Target:",
        TARGET
    )

    print(
        "\nOutput files:"
    )

    print(
        "  Ti_train_dataset_PCA.csv"
    )

    print(
        "  Zr_dataset_PCA.csv"
    )

    print(
        "  Ti_train_dataset.csv"
    )

    print(
        "  Zr_dataset.csv"
    )

    print(
        "  composition_features_all.csv"
    )

    print(
        "  PCA_space_all.csv"
    )


    print(
        "  PCA_domain_distance.csv"
    )

    print(
        "  columns.pkl"
    )

    print(
        "  scaler.pkl"
    )

    print(
        "  PCA.pkl"
    )

    print(
        "  pca_columns.pkl"
    )

    print(
        "  temperature_scaler.pkl"
    )

    print(
        "  magpie_columns.pkl"
    )

    print(
        "  element_columns.pkl"
    )


# ============================================================
# Program entry
# ============================================================

if __name__ == "__main__":

    main()
