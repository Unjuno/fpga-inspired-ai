// Pipeline the payload in parallel with the mask, then gather by lane ID.
module gather(input clk,input [7:0] valid,input [55:0] ids,
              output reg [55:0] packed_ids,output reg [3:0] count);
wire [27:0] mapping;
compact control(clk,valid,mapping);
reg [55:0] first,second;
integer i;
always @(posedge clk) begin
    first<=ids;
    second<=first;
    count<=mapping[27:24];
    for(i=0;i<8;i=i+1)
        packed_ids[i*7 +: 7]<=i<mapping[27:24] ?
            second[mapping[i*3 +: 3]*7 +: 7] : 7'b0;
end
endmodule
