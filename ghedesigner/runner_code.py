from pathlib import Path
from time import time

from ghedesigner.district_system import GHEHPSystem


def main():
    # input_file_path = Path(
    #     "..\\Documents\\research\\GHEDesigner csv results\\simple system\\simp_sys_const_COP_no_UGT.json"
    # )
    # output_file_path = Path(
    #     "..\\Documents\\research\\GHEDesigner csv results\\simple system\\simp_sys_const_COP_no_UGT.csv"
    # )

    input_file_path = Path(
        "..\\demos\\BALTIMORE_simulate_1_pipe_3_ghe_6_bldg_VALIDATION_GLHEPro.json"
    )
    output_file_path = Path(
        "results\\simulation_results.csv"
    )

    start_time = time()
    system = GHEHPSystem(input_file_path)
    system.solve_system()
    end_time = time()

    system.create_output(output_file_path)

    print(f"Total time taken: {end_time - start_time:.2f} seconds")


if __name__ == "__main__":
    main()
