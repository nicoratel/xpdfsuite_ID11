"""Tab "I(q) Frame evolution": fit of the I(q) peaks and their evolution as a function of frame number."""

import json
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from xpdfsuite_ID11.app_utilities import open_fig_in_browser
from xpdfsuite_ID11.peakfit import fit_peak_pseudovoigt


def render() -> None:
    st.markdown("## 📊 I(q) Frame evolution")
    iq_raw_data = st.session_state.get("iq_raw_data")


    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Select the I(q) peaks to monitor")

        peak_positions = st.text_input("Selection of the peak positions to monitor (format: X, Y, Z...)",
                value="1.0, 2.0",
                help="Enter the peak positions to monitor, separated by commas.")

        # Convert the string "1, 2" into a tuple (1, 2)
        try:
            positions = tuple(float(x.strip()) for x in peak_positions.split(","))
        except ValueError:
            st.error("Please enter valid numbers separated by commas.")

    with col2:
        st.markdown("### Select the fitting window for each peak")
        fit_windowiq = st.number_input("Width of the dq fit window around each peak",
                value=0.4,
                step=0.01,
                help="Enter the width of the fit window (deltaQ) around each peak.")


    ######################"  Execution button to fit peaks and plot evolution  ########################"

    if st.button("Fit I(q) peaks and plot evolution", type="primary"):

        iq_raw_data = st.session_state.get("iq_raw_data")

        if iq_raw_data is None:
            st.error("Please plot I(q) data first in the previous tab.")
        else:
            peak_evolution = {}

            bins = iq_raw_data["bins"]
            total = len(bins) * len(positions)
            done = 0

            progress_bar = st.progress(0.0, text="Starting peak fitting...")

            for bin_data in bins:
                qsample = bin_data["qsample"]
                Isample = bin_data["Isample"]
                # first frame of the group: used as the x value
                frame_value = bin_data["frame"]
                peak_evolution[frame_value] = {}

                for peak_pos in positions:
                    try:
                        popt, pcov, area = fit_peak_pseudovoigt(
                            qsample, Isample, position=peak_pos,
                            window=fit_windowiq, plot=False
                        )
                        peak_evolution[frame_value][peak_pos] = {
                            'amplitude': popt[0],
                            'center': popt[1],
                            'fwhm': popt[2],
                            'eta': popt[3],
                            'bkg': popt[4],
                            'area': area,
                        }
                    except Exception as e:
                        print(f"Peak fitting failed for frame {frame_value} at peak position {peak_pos}: {e}")
                        peak_evolution[frame_value][peak_pos] = None

                    done += 1
                    progress_bar.progress(
                        done / total,
                        text=f"Fitting peaks... {done}/{total} (frame {frame_value}, peak {peak_pos} Å)"
                    )

            progress_bar.empty()  # remove the bar once finished
            st.session_state["peak_evolution"] = peak_evolution

            # make plotly plots for each peak position

            # Configuration of the 4 subplots: (key, Y axis title, row, column)
            panels = [
                ('amplitude', 'Peak Amplitude', 1, 1),
                ('area',      'Peak Area',      1, 2),
                ('fwhm',      'Peak FWHM',      2, 1),
                ('center',    'Peak Center',    2, 2),
            ]

            fig2 = make_subplots(
                rows=2, cols=2,
                subplot_titles=[p[1] for p in panels],
                horizontal_spacing=0.1,
                vertical_spacing=0.15,
            )

            colors = px.colors.qualitative.Plotly  # one color per peak, consistent across the 4 plots

            for i, peak_pos in enumerate(positions):
                # Collect the data for this peak
                frame_numbers = []
                data = {'amplitude': [], 'area': [], 'fwhm': [], 'center': []}

                for frame_value in sorted(peak_evolution.keys()):
                    peak_data = peak_evolution[frame_value][peak_pos]
                    if peak_data is not None:
                        frame_numbers.append(frame_value)
                        for key in data:
                            data[key].append(peak_data[key])

                # Add one trace per subplot
                for key, ylabel, row, col in panels:
                    fig2.add_trace(
                        go.Scatter(
                            x=frame_numbers,
                            y=data[key],
                            mode='lines+markers',
                            name=f'Peak at {peak_pos} Å',
                            legendgroup=f'peak_{peak_pos}',      # clicking on the legend hides the peak everywhere
                            showlegend=(row == 1 and col == 1),  # a single legend entry per peak
                            line=dict(color=colors[i % len(colors)]),
                            marker=dict(symbol='circle'),
                        ),
                        row=row, col=col,
                    )

            # Axes: labels and grids
            for key, ylabel, row, col in panels:
                fig2.update_xaxes(title_text='Frame number', showgrid=True, row=row, col=col)
                fig2.update_yaxes(title_text=ylabel, showgrid=True, row=row, col=col)

            fig2.update_layout(
                title_text='Evolution of I(q) Peaks vs Frame number',
                height=800,
                width=1200,
                template='plotly_white',
                hovermode='x unified',
            )

            st.session_state["fig2_iq_peaks"] = fig2

    fig2_display = st.session_state.get("fig2_iq_peaks")
    if fig2_display is not None:
        st.plotly_chart(fig2_display, use_container_width=True)
        if st.button("🪟 Open in a separate window", key="open_window_iq_peaks"):
            html = fig2_display.to_html(
                full_html=True,
                include_plotlyjs=True,
                config={"responsive": True},
            )
            # Inject the tab title
            fig_title = f"I(Q) peak fit:{st.session_state.get('samplename', 'Unknown')}"
            open_fig_in_browser(fig2_display, tab_title=fig_title, filename=f"fit_peaks_iq_{st.session_state.get('samplename', 'Unknown')}.html")

    st.download_button(
        label="Download I(q) peak evolution data as JSON",
        data=json.dumps(st.session_state.get("peak_evolution"), indent=4,default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
        file_name=f"IQ_peak_evolution_data_{st.session_state.get('samplename')}.json",
        mime="application/json",
        key="download_iq_peak_evolution_data"
    )
