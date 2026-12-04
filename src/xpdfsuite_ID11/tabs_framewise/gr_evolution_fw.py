"""Tab "G(r) Frame evolution": fit of the G(r) peaks and their evolution as a function of frame number."""

import json
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from xpdfsuite_ID11.app_utilities import open_fig_in_browser
from xpdfsuite_ID11.peakfit import fit_peak_pseudovoigt


def render() -> None:
    st.markdown("## 📊 PDF peaks Frame evolution")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Select the PDF peaks to monitor")
        peak_positions = st.text_input("Selection of the peak positions to monitor (format: X, Y, Z...)",
                value="2.3, 2.9",
                help="Enter the peak positions to monitor, separated by commas.")

        # Convert the string "1, 2" into a tuple (1, 2)
        try:
            positions = tuple(float(x.strip()) for x in peak_positions.split(","))
        except ValueError:
            st.error("Please enter valid numbers separated by commas.")

    with col2:
        st.markdown("### Select the fitting window for each peak")
        fit_window = st.number_input("Width of the fit window around each peak",
                value=0.4,
                step=0.01,
                help="Enter the width of the fit window around each peak.")


    ######################"  Execution button to fit peaks and plot evolution  ########################"

    if st.button("Fit PDF peaks and plot evolution", type="primary"):
        res = st.session_state.get("res")

        if res is None:
            st.error("Please compute the PDF first in the previous tab.")
        else:
            peak_evolution = {}
            nb_frame_groups = len(res)
            progress_bar_peaks = st.progress(0, text="Fitting peaks...")
            for group_idx, (frame_group, data) in enumerate(res.items()):
                    r = res[frame_group]['r']
                    G = res[frame_group]['G']
                    # first frame of the group: used as the x value
                    frame_value = res[frame_group]['frame']
                    peak_evolution[frame_value] = {}
                    for peak_pos in positions:
                        print(f"Fitting peak at {peak_pos} Å for frame group {frame_group} (frame={frame_value})")
                        try:
                            popt, pcov, area = fit_peak_pseudovoigt(r, G, position=peak_pos, window=fit_window, plot=False)
                            peak_evolution[frame_value][peak_pos] = {
                                'amplitude': popt[0],
                                'center': popt[1],
                                'fwhm': popt[2],
                                'eta': popt[3],
                                'bkg': popt[4],
                                'area': area
                            }
                        except Exception as e:
                            print(f"Peak fitting failed for frame group {frame_group} at peak position {peak_pos}: {e}")
                            peak_evolution[frame_value][peak_pos] = None
                    progress_bar_peaks.progress((group_idx + 1) / nb_frame_groups, text=f"Fitting peaks {group_idx + 1}/{nb_frame_groups}")

            progress_bar_peaks.empty()
            # make plotly plots for each peak position

            # Configuration of the 4 subplots: (key, Y axis title, row, column)
            panels = [
                ('amplitude', 'Peak Amplitude', 1, 1),
                ('area',      'Peak Area',      1, 2),
                ('fwhm',      'Peak FWHM',      2, 1),
                ('center',    'Peak Center',    2, 2),
            ]

            fig = make_subplots(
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
                    fig.add_trace(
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
                fig.update_xaxes(title_text='Frame number', showgrid=True, row=row, col=col)
                fig.update_yaxes(title_text=ylabel, showgrid=True, row=row, col=col)

            fig.update_layout(
                title_text='Evolution of PDF Peaks vs Frame number',
                height=800,
                width=1200,
                template='plotly_white',
                hovermode='x unified',
            )

            st.session_state["fig_pdf_peaks"] = fig
            st.session_state["pdf_peak_evolution"] = peak_evolution  # <-- to be added

    fig_pdf_peaks_display = st.session_state.get("fig_pdf_peaks")
    if fig_pdf_peaks_display is not None:
        st.plotly_chart(fig_pdf_peaks_display, use_container_width=True)
        if st.button("🪟 Open in a separate window", key="open_window_pdf_peaks"):


            html = fig_pdf_peaks_display.to_html(
                full_html=True,
                include_plotlyjs=True,
                config={"responsive": True},
            )
            # Inject the tab title
            fig_title = f"G(r) peak fit:{st.session_state.get('samplename', 'Unknown')}"
            open_fig_in_browser(fig_pdf_peaks_display, tab_title=fig_title, filename=f"fit_peaks_gr_{st.session_state.get('samplename', 'Unknown')}.html")
    st.download_button(
        label="Download PDF peak evolution data as JSON",
        data=json.dumps(st.session_state.get("pdf_peak_evolution"), indent=4,default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
        file_name=f"PDF_peak_evolution_data_{st.session_state.get('samplename')}.json",
        mime="application/json",
        key="download_pdf_peak_evolution_data"
    )
